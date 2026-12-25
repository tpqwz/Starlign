//! Run MMS-300M and stitch frame log-probabilities.
//!
//! Each window is 20 seconds of audio plus 2 seconds of context on each side.
//! Only frames whose receptive-field center falls inside the core are kept, and
//! each frame stores that center time so chunks do not drift apart.

use crate::audio::{read_pcm_range, SAMPLE_RATE};
use crate::ctc::{self, Emissions};
use crate::runtime;
use anyhow::{anyhow, bail, Context, Result};
use half::f16;
use ndarray::Array2;
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use std::process::Command;

const CORE_SECONDS: f64 = 20.0;
const CONTEXT_SECONDS: f64 = 2.0;
/// Center of MMS frame 0, in samples, for the unpadded conv stack
/// kernels [10,3,3,3,3,2,2] and strides [5,2,2,2,2,2,2]. Later frames step by 320.
const FRAME_CENTER0: f64 = 199.5;
const FRAME_HOP: f64 = 320.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// CUDA, then the CPU.
    Auto,
    Cpu,
    Cuda,
    /// Any GPU through ONNX Runtime's WebGPU plugin: Vulkan, Direct3D 12, or Metal.
    /// Auto never picks it: a software Vulkan driver such as lavapipe looks
    /// like a GPU to ONNX Runtime and runs far slower than the CPU.
    WebGpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Provider {
    Cpu,
    Cuda,
    WebGpu,
}

impl Provider {
    fn name(self) -> &'static str {
        match self {
            Provider::Cpu => "cpu",
            Provider::Cuda => "cuda",
            Provider::WebGpu => "webgpu",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Provider::Cpu => "CPU execution provider",
            Provider::Cuda => "CUDA execution provider",
            Provider::WebGpu => "WebGPU execution provider",
        }
    }
}

const WEBGPU_EP: &str = "WebGpuExecutionProvider";

/// CPU threads, how many full-length windows go to the model in one call, and
/// which model file a CPU run prefers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// None leaves the count to ONNX Runtime, which uses one thread per physical core.
    pub threads: Option<usize>,
    pub batch: usize,
    pub cpu_model: Option<CpuModel>,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            threads: None,
            batch: 1,
            cpu_model: None,
        }
    }
}

/// An fp32 copy of the model for runs that land on the CPU, where it is about
/// twice as fast as fp16. The main model is used when this one is missing,
/// will not load, or fails while running.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuModel {
    pub path: PathBuf,
    pub download: bool,
}

struct Window {
    core_start: u64,
    core_end: u64,
    win_start: u64,
    win_end: u64,
}

impl Window {
    fn len(&self) -> u64 {
        self.win_end - self.win_start
    }
}

fn windows(samples: u64) -> Vec<Window> {
    let core = (CORE_SECONDS * SAMPLE_RATE as f64) as u64;
    let context = (CONTEXT_SECONDS * SAMPLE_RATE as f64) as u64;
    let mut out = Vec::new();
    let mut core_start = 0u64;
    while core_start < samples {
        let core_end = (core_start + core).min(samples);
        out.push(Window {
            core_start,
            core_end,
            win_start: core_start.saturating_sub(context),
            win_end: (core_end + context).min(samples),
        });
        core_start = core_end;
    }
    out
}

/// Consecutive windows of one length, at most `batch` long. The first and last
/// windows are shorter than the rest, so they end up alone.
fn batches(windows: &[Window], batch: usize) -> Vec<std::ops::Range<usize>> {
    let batch = batch.max(1);
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < windows.len() {
        let mut end = start + 1;
        while end < windows.len()
            && end - start < batch
            && windows[end].len() == windows[start].len()
        {
            end += 1;
        }
        out.push(start..end);
        start = end;
    }
    out
}

pub fn emit_pcm(
    pcm: &Path,
    samples: u64,
    model_path: &Path,
    device: Device,
    tuning: Tuning,
) -> Result<(Emissions, String)> {
    if samples == 0 {
        bail!("no audio to emit");
    }
    if !model_path.is_file() {
        bail!("model not found: {}", model_path.display());
    }
    let mut model = Model::open(model_path, device, &tuning)?;
    let windows = windows(samples);
    let mut data = Vec::new();
    let mut times = Vec::new();
    let mut classes = ctc::CLASSES;
    let started = std::time::Instant::now();
    for group in batches(&windows, tuning.batch) {
        let group = &windows[group];
        let mut inputs = Vec::with_capacity(group.len());
        for window in group {
            let mut samples = read_pcm_range(pcm, window.win_start, window.win_end)?;
            normalize(&mut samples);
            inputs.push(samples);
        }
        let outputs = match model.run(&inputs) {
            Ok(outputs) => outputs,
            Err(err) if model.device != "cpu" && device == Device::Auto => {
                // A second session in this process aborts inside ONNX Runtime
                // after a GPU provider has already been created. Start a
                // fresh process on CPU instead.
                crate::say!("{} inference failed: {err}", model.device);
                crate::say!("relaunching on CPU");
                relaunch_on_cpu();
            }
            Err(err) if model.on_cpu_model => {
                crate::say!(
                    "fp32 model failed ({err:#}); continuing with {}",
                    model_path.display()
                );
                model.reload(model_path, tuning.threads)?;
                model.run(&inputs)?
            }
            Err(err) => return Err(err),
        };
        for (window, logits) in group.iter().zip(&outputs) {
            if logits.classes != 0 {
                classes = logits.classes;
            }
            for frame in 0..logits.frames {
                let center = window.win_start as f64 + logits.center0 + frame as f64 * logits.hop;
                if center < window.core_start as f64 || center >= window.core_end as f64 {
                    continue;
                }
                let row = &logits.data[frame * logits.classes..(frame + 1) * logits.classes];
                data.extend_from_slice(row);
                times.push(center / SAMPLE_RATE as f64);
            }
        }
        let done =
            group.last().map(|window| window.core_end).unwrap_or(0) as f64 / SAMPLE_RATE as f64;
        let total = samples as f64 / SAMPLE_RATE as f64;
        let rate = done / started.elapsed().as_secs_f64().max(0.001);
        crate::say!("emit {done:.0}/{total:.0}s  {:.2}x  {}", rate, model.device);
    }
    if times.is_empty() {
        bail!("the acoustic model produced no frames");
    }
    ctc::log_softmax_rows(&mut data, classes);
    let device_name = model.device.clone();
    Ok((
        Emissions {
            classes,
            data,
            times,
        },
        device_name,
    ))
}

struct Logits {
    data: Vec<f32>,
    frames: usize,
    classes: usize,
    center0: f64,
    hop: f64,
}

struct Model {
    #[allow(dead_code)]
    env: ort::environment::Environment,
    session: Session,
    input_name: String,
    mask_name: Option<String>,
    input_f16: bool,
    mask_i64: bool,
    device: String,
    /// True while the session holds the fp32 CPU model rather than the main one.
    on_cpu_model: bool,
}

impl Model {
    fn open(path: &Path, device: Device, tuning: &Tuning) -> Result<Self> {
        let threads = tuning.threads;
        let env = environment(matches!(device, Device::Auto | Device::Cuda))?;
        let gpus: &[Provider] = match device {
            Device::Cpu => &[],
            Device::Cuda => &[Provider::Cuda],
            Device::WebGpu => &[Provider::WebGpu],
            Device::Auto => &[Provider::Cuda],
        };
        let mut opened = None;
        let mut provider = Provider::Cpu;
        for &gpu in gpus {
            match open_session(&env, path, gpu, threads) {
                Ok(session) => {
                    opened = Some(session);
                    provider = gpu;
                    break;
                }
                Err(err) if device == Device::Auto => {
                    crate::say!("{} unavailable ({err:#})", gpu.label());
                }
                Err(err) => return Err(err),
            }
        }
        let mut path = path;
        let mut on_cpu_model = false;
        if opened.is_none() {
            if let Some(cpu) = &tuning.cpu_model {
                match open_cpu_model(&env, cpu, threads) {
                    Ok(session) => {
                        opened = Some(session);
                        path = &cpu.path;
                        on_cpu_model = true;
                    }
                    Err(err) => crate::say!("{err:#}; using {}", path.display()),
                }
            }
        }
        if opened.is_none() {
            opened = Some(open_session(&env, path, Provider::Cpu, threads)?);
        }
        let device_name = provider.name();
        let mut model = Self {
            env,
            session: opened.unwrap(),
            input_name: String::new(),
            mask_name: None,
            input_f16: false,
            mask_i64: true,
            device: device_name.to_string(),
            on_cpu_model,
        };
        model.describe(path)?;
        crate::say!("running on {device_name}");
        Ok(model)
    }

    /// Replace the fp32 CPU model with the main one, in the same environment.
    fn reload(&mut self, path: &Path, threads: Option<usize>) -> Result<()> {
        self.session = open_session(&self.env, path, Provider::Cpu, threads)?;
        self.on_cpu_model = false;
        self.describe(path)
    }

    fn describe(&mut self, path: &Path) -> Result<()> {
        let session = &self.session;
        let mut input_name = String::new();
        let mut mask_name = None;
        let mut input_f16 = false;
        let mut mask_i64 = true;
        crate::say!("model {}", path.display());
        for input in session.inputs() {
            let name = input.name().to_string();
            let dtype = format!("{:?}", input.dtype()).to_ascii_lowercase();
            crate::say!("  input {name} {dtype}");
            if name.to_ascii_lowercase().contains("mask") {
                mask_name = Some(name);
                mask_i64 = !dtype.contains("int32") || dtype.contains("int64");
            } else if input_name.is_empty() {
                input_name = name;
                input_f16 = dtype.contains("float16") || dtype.contains("f16");
            }
        }
        for output in session.outputs() {
            crate::say!("  output {} {:?}", output.name(), output.dtype());
        }
        if input_name.is_empty() {
            bail!("model has no inputs");
        }
        self.input_name = input_name;
        self.mask_name = mask_name;
        self.input_f16 = input_f16;
        self.mask_i64 = mask_i64;
        Ok(())
    }

    /// One model call for windows of equal length. Returns their logits in order.
    fn run(&mut self, windows: &[Vec<f32>]) -> Result<Vec<Logits>> {
        let rows = windows.len();
        let length = windows.first().map(Vec::len).unwrap_or(0);
        if rows == 0 || windows.iter().any(|window| window.len() != length) {
            bail!("a batch needs windows of one length");
        }
        let frames_hint = conv_out_len(length);
        let (center0, hop) = if frames_hint > 0 {
            (FRAME_CENTER0, FRAME_HOP)
        } else {
            (0.5, length as f64 / 1.0)
        };
        let outputs = self.run_session(windows, length)?;
        let output = &outputs[0];
        let (shape, data) = match output.try_extract_tensor::<f32>() {
            Ok((shape, data)) => {
                let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
                (shape, data.to_vec())
            }
            Err(_) => {
                let (shape, data) = output
                    .try_extract_tensor::<f16>()
                    .context("model output is neither f32 nor f16")?;
                let shape: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
                let data: Vec<f32> = data.iter().copied().map(f16::to_f32).collect();
                (shape, data)
            }
        };
        let (batch, frames, classes) = match shape.as_slice() {
            [batch, frames, classes] => (*batch, *frames, *classes),
            [frames, classes] => (1, *frames, *classes),
            other => bail!("unexpected logits shape {other:?}"),
        };
        if batch != rows || batch * frames * classes != data.len() {
            bail!(
                "logits length {} does not match {rows}x{frames}x{classes}",
                data.len()
            );
        }
        let hop = if frames_hint > 0 && frames > 0 {
            hop
        } else if frames > 0 {
            length as f64 / frames as f64
        } else {
            hop
        };
        let center0 = if frames_hint == frames {
            center0
        } else {
            hop * 0.5
        };
        let per_row = frames * classes;
        Ok(data
            .chunks_exact(per_row.max(1))
            .take(rows)
            .map(|row| Logits {
                data: row.to_vec(),
                frames,
                classes,
                center0,
                hop,
            })
            .collect())
    }

    fn run_session(
        &mut self,
        windows: &[Vec<f32>],
        length: usize,
    ) -> Result<ort::session::SessionOutputs<'_>> {
        let input_name = self.input_name.clone();
        let mask_name = self.mask_name.clone();
        let rows = windows.len();
        if self.input_f16 {
            let data: Vec<f16> = windows
                .iter()
                .flat_map(|window| window.iter().copied().map(f16::from_f32))
                .collect();
            let values = Tensor::from_array(Array2::from_shape_vec((rows, length), data)?)?;
            return self.bind_and_run(input_name, values, mask_name, rows, length);
        }
        let data: Vec<f32> = windows.iter().flatten().copied().collect();
        let values = Tensor::from_array(Array2::from_shape_vec((rows, length), data)?)?;
        self.bind_and_run(input_name, values, mask_name, rows, length)
    }

    fn bind_and_run<T: ort::value::PrimitiveTensorElementType + std::fmt::Debug>(
        &mut self,
        input_name: String,
        values: Tensor<T>,
        mask_name: Option<String>,
        rows: usize,
        length: usize,
    ) -> Result<ort::session::SessionOutputs<'_>> {
        let outputs = if let Some(mask_name) = mask_name {
            if self.mask_i64 {
                let mask = Tensor::from_array(Array2::<i64>::ones((rows, length)))?;
                self.session.run(ort::inputs![
                    input_name.as_str() => values,
                    mask_name.as_str() => mask,
                ])?
            } else {
                let mask = Tensor::from_array(Array2::<i32>::ones((rows, length)))?;
                self.session.run(ort::inputs![
                    input_name.as_str() => values,
                    mask_name.as_str() => mask,
                ])?
            }
        } else {
            self.session
                .run(ort::inputs![input_name.as_str() => values])?
        };
        Ok(outputs)
    }
}

fn environment(preload_cuda: bool) -> Result<ort::environment::Environment> {
    let builder = if let Some(dir) = runtime::runtime_lib_dir() {
        if preload_cuda && runtime::lib_dir_has_cuda(&dir) {
            let _ = ort::ep::cuda::preload_dylibs(None, Some(dir.as_path()));
            let _ = ort::util::preload_dylib(dir.join(runtime::shared_provider_file()));
            let _ = ort::util::preload_dylib(dir.join(runtime::cuda_provider_file()));
        }
        ort::init_from(dir.join(runtime::ort_library_file())).map_err(|err| match err {
            // Older runtimes abort on Linux before a session opens, and the WebGPU
            // plugin needs 1.24.4.
            ort::LoadDynamicError::BadVersion { version_str, .. } => anyhow!(
                "ONNX Runtime {version_str} in {} is too old. Starlign needs 1.{} or newer and ships with 1.32.0. Replace those files with the ones from {ORT_RELEASE}",
                dir.display(),
                ort::MINOR_VERSION
            ),
            err => anyhow!(err).context("loading ONNX Runtime"),
        })?
    } else {
        ort::init()
    };
    builder
        .with_name("starlign")
        .with_telemetry(false)
        .build()
        .map_err(|err| anyhow!("onnx runtime: {err}"))
}

const ORT_RELEASE: &str = "https://github.com/microsoft/onnxruntime/releases/tag/v1.32.0";

fn open_session(
    env: &ort::environment::Environment,
    path: &Path,
    provider: Provider,
    threads: Option<usize>,
) -> Result<Session> {
    // SessionBuilder errors carry the builder and are not Send, so they cannot
    // use `?` into anyhow. Convert them to a string here.
    let mut builder = Session::builder(env).map_err(|err| anyhow!("session: {err}"))?;
    // Every branch names its provider. With none, ONNX Runtime picks one by
    // device policy, and 1.22 aborts on Linux when it finds no devices.
    match provider {
        Provider::Cuda => {
            builder = builder
                .with_execution_providers([ort::ep::CUDA::default()
                    .with_device_id(0)
                    // Heuristic search fails on this cuDNN for the wav2vec positional
                    // convolution (HEURISTIC_QUERY_FAILED). The default algorithm runs.
                    .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Default)
                    .build()
                    .error_on_failure()])
                .map_err(|err| anyhow!("cuda provider: {err}"))?;
        }
        Provider::WebGpu => {
            register_webgpu(env)?;
            let device = env
                .devices()
                .find(|device| device.ep().is_ok_and(|ep| ep == WEBGPU_EP))
                .ok_or_else(|| anyhow!("the WebGPU plugin found no GPU"))?;
            let hardware = device.hardware_device();
            let vendor = hardware.vendor().ok().filter(|vendor| !vendor.is_empty());
            crate::say!(
                "webgpu device: {:?}{}",
                hardware.ty(),
                vendor
                    .map(|vendor| format!(" from {vendor}"))
                    .unwrap_or_default()
            );
            builder = builder
                .with_devices([device], None)
                .map_err(|err| anyhow!("webgpu provider: {err}"))?;
        }
        Provider::Cpu => {
            builder = builder
                .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
                .map_err(|err| anyhow!("cpu provider: {err}"))?;
            if let Some(threads) = threads {
                builder = builder
                    .with_intra_threads(threads.max(1))
                    .map_err(|err| anyhow!("cpu threads: {err}"))?;
            }
        }
    }
    builder
        .commit_from_file(path)
        .map_err(|err| anyhow!("loading {}: {err}", path.display()))
}

/// Load the WebGPU plugin that sits beside ONNX Runtime. It needs ONNX Runtime
/// 1.24.4 or newer, and on Linux the system Vulkan loader.
fn register_webgpu(env: &ort::environment::Environment) -> Result<()> {
    let dir = runtime::runtime_lib_dir()
        .ok_or_else(|| anyhow!("no ONNX Runtime folder beside the tool"))?;
    let plugin = dir.join(runtime::webgpu_provider_file());
    if !plugin.is_file() {
        bail!(
            "WebGPU needs {} in {}. It comes in the starlign-<platform>-webgpu zip on https://github.com/tpqwz/Starlign/releases/tag/alpha",
            runtime::webgpu_provider_file(),
            dir.display()
        );
    }
    env.register_ep_library("webgpu", &plugin)
        .map_err(|err| anyhow!("loading {}: {err}", plugin.display()))
}

fn open_cpu_model(
    env: &ort::environment::Environment,
    cpu: &CpuModel,
    threads: Option<usize>,
) -> Result<Session> {
    if !cpu.path.is_file() {
        if !cpu.download {
            bail!(
                "fp32 model not found at {}. On the CPU it runs about twice as fast as fp16. Pass --download to fetch it (1.3 GB)",
                cpu.path.display()
            );
        }
        crate::say!("fetching the fp32 model, which runs about twice as fast on the CPU (1.3 GB)");
        crate::pipeline::download_model(crate::pipeline::MODEL_FP32_URL, &cpu.path)
            .context("fp32 model download")?;
    }
    open_session(env, &cpu.path, Provider::Cpu, threads).context("fp32 model")
}

fn relaunch_on_cpu() -> ! {
    let exe = std::env::current_exe().unwrap_or_else(|_| std::path::PathBuf::from("starlign"));
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut replaced = false;
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--device" && index + 1 < args.len() {
            args[index + 1] = "cpu".to_string();
            replaced = true;
            break;
        }
        if args[index].starts_with("--device=") {
            args[index] = "--device=cpu".to_string();
            replaced = true;
            break;
        }
        index += 1;
    }
    if !replaced {
        args.push("--device".to_string());
        args.push("cpu".to_string());
    }
    let mut command = Command::new(exe);
    command.args(&args);
    // exec keeps the same process, so a second ONNX Runtime environment is
    // never created in-process. Windows has no exec; wait for the child and
    // return its status. The child inherits the piped output.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = command.exec();
        crate::say!("failed to relaunch on CPU: {err}");
        std::process::exit(1);
    }
    #[cfg(not(unix))]
    {
        match command.status() {
            Ok(status) => std::process::exit(status.code().unwrap_or(1)),
            Err(err) => {
                crate::say!("failed to relaunch on CPU: {err}");
                std::process::exit(1);
            }
        }
    }
}

fn normalize(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    let n = samples.len() as f32;
    let mean = samples.iter().sum::<f32>() / n;
    let var = samples
        .iter()
        .map(|sample| {
            let delta = *sample - mean;
            delta * delta
        })
        .sum::<f32>()
        / n;
    let inv = 1.0 / (var + 1e-7).sqrt();
    for sample in samples {
        *sample = (*sample - mean) * inv;
    }
}

fn conv_out_len(mut n: usize) -> usize {
    const KERNELS: [usize; 7] = [10, 3, 3, 3, 3, 2, 2];
    const STRIDES: [usize; 7] = [5, 2, 2, 2, 2, 2, 2];
    for index in 0..7 {
        if n < KERNELS[index] {
            return 0;
        }
        n = (n - KERNELS[index]) / STRIDES[index] + 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_hold_full_windows_and_leave_short_edges_alone() {
        let samples = (95.0 * SAMPLE_RATE as f64) as u64;
        let windows = windows(samples);
        assert_eq!(windows.len(), 5);
        let groups = batches(&windows, 2);
        assert_eq!(groups, vec![0..1, 1..3, 3..4, 4..5]);
        for group in &groups {
            let len = windows[group.start].len();
            assert!(windows[group.clone()]
                .iter()
                .all(|window| window.len() == len));
        }
        assert_eq!(batches(&windows, 1).len(), windows.len());
        assert_eq!(
            batches(&windows, 8),
            vec![0..1, 1..4, 4..5],
            "the last window is shorter than the full ones"
        );
    }

    #[test]
    fn conv_length_matches_the_320_sample_hop() {
        let frames = conv_out_len(16_000);
        assert!(frames > 40 && frames < 60, "{frames}");
        let last = FRAME_CENTER0 + (frames - 1) as f64 * FRAME_HOP;
        assert!(last < 16_000.0, "{last}");
    }
}
