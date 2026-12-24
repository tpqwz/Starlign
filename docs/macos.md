# Building Starlign for macOS

A Linux machine cannot link this program for a Mac. The Apple SDK stays on a Mac. Nothing in this tree downloads one.

The source already typechecks for `aarch64-apple-darwin` and `x86_64-apple-darwin`. There is no NVIDIA CUDA on a Mac. The Apple GPU works through WebGPU (`--device webgpu`, or WebGPU in the window). The window and the command line are the same binary.

## On a Mac

Install the Xcode Command Line Tools, Rust, and CMake (`brew install cmake`). CMake builds libopus, the Opus decoder. From `starlign/`:

```bash
cargo build --release --locked
```

That binary matches the Mac it was built on. The other architecture:

```bash
rustup target add x86_64-apple-darwin
cargo build --release --locked --target x86_64-apple-darwin
```

On an Intel Mac, add `aarch64-apple-darwin` instead.

The program loads ONNX Runtime 1.24 or newer by name, and stops with a message if it finds an older one. On Apple Silicon, download the official 1.32 archive:

<https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-osx-arm64-1.32.0.tgz>

It contains `lib/libonnxruntime.dylib`. Put that `lib` directory next to the `starlign` binary. For WebGPU, add `libonnxruntime_providers_webgpu.dylib` from Microsoft's `onnxruntime-ep-webgpu` wheel on PyPI (the `macosx_14_0_universal2` one; a wheel is a zip):

```text
starlign
lib/libonnxruntime.dylib
lib/libonnxruntime.1.32.0.dylib
lib/libonnxruntime_providers_webgpu.dylib
```

Microsoft stopped building ONNX Runtime for Intel Macs after 1.22, which is too old. On an Intel Mac you need an ONNX Runtime 1.24 or newer built for `x86_64`, by yourself or from a third party. The WebGPU wheel above also holds the Intel half.

`STARLIGN_RUNTIME` can point at another directory that holds those dylibs. Do not commit the dylibs. The MMS weights are a separate CC-BY-NC 4.0 download and stay out of the repository too. The window can download them when "Download the model if it is missing" is checked.

## On GitHub

`.github/workflows/release.yml` builds Linux and Windows on GitHub's machines. It runs on every push to `main`, and when someone starts it from the Actions tab. A tag named `v*` publishes that tag instead of refreshing `alpha`.

There is no Mac zip for now. GitHub's macOS arm64 machines were often not free, and a Mac job that never started held up the whole release. To bring it back, add this entry to the build matrix in `release.yml`, and add `aarch64-apple-darwin:Apple Silicon Mac` to the list in the publish step:

```yaml
- os: macos-latest
  target: aarch64-apple-darwin
  archive: onnxruntime-osx-arm64-1.32.0
  ext: tgz
  ort: 1.32.0
  webgpu: macosx_14_0_universal2
```

That zip would hold the official ONNX Runtime 1.32 library and the WebGPU plugin in `lib/` next to the binary. There is no Intel Mac zip. The weights are not in the zip. CUDA is not in the zip. The release is marked as a prerelease.
