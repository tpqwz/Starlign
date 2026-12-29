# Starlign

<img src="docs/window.png" width="720" alt="The Starlign window. Split is Chapter, and the queue is empty.">

This is alpha. The tool is early, and it may still shift.

Starlign lines up an audiobook with an EPUB and writes an EPUB 3 media overlay. With no split, the sound is put in as it was. A split makes each chapter file into MP3. ffmpeg is fetched when it is missing, if you ask. It is not in the release zip. ffmpeg is GPL. The build also holds LAME, which is LGPL.

One Rust tool does the work. A window opens when you start it. The same tool also runs from the shell as `run`, `emit`, or `align`.

The window holds audiobook-and-EPUB pairs and runs them one after another. The book must already be an EPUB.

## New in this update

- **Long audiobooks now work.** A full run on an 11.6 hour m4b and its EPUB used to stop with "unexpected end of bitstream". Some m4b files carry a short AAC header that the sound reader refused. Starlign now mends it, and the run goes through.
- **The window opens on Wayland.** It used to say "DISPLAY is not set". Both X11 and Wayland work now.
- **Books in other languages.** Starlign was checked on eleven languages, and all of them line up well. See [Tests](#tests). It reads each book's language from the EPUB. Numbers written as digits are spoken as English words only in English text. The skip rules for contents, copyright, notes, and the like now know those titles in ten more languages.
- **Any GPU, through WebGPU.** Pick WebGPU in the window, or pass `--device webgpu`. It runs on Vulkan, Direct3D 12, or Metal, so AMD, Intel, and Apple GPUs can help. See [Speed](#speed).
- **Two zips for each system.** The plain zip is the lean one: the tool and ONNX Runtime 1.32, about 20 MB on Linux. The `-webgpu` zip adds Microsoft's WebGPU add-on, for any GPU. The speech model is a separate download, so you take only what you need. See [Downloads](#downloads).
- **ONNX Runtime 1.32.** The zips now carry ONNX Runtime 1.32. The 1.22 that came before could abort on machines with no GPU. If an older ONNX Runtime is found, Starlign stops and says where to get the new one.
- **Honest device report.** Starlign said "cuda" on machines where CUDA had failed to load. It now says "cpu" when it runs on the CPU.
- **Scratch file is safe.** The decoded sound used to go to `/tmp`, which is held in memory on many Linux systems, and a long book could fill it. It now sits beside your output, and it is removed if a run fails.
- **Use all your cores.** The old cap of 16 threads is gone. New flags `--threads` and `--batch` are on `run` and `emit`. See [Speed](#speed).
- **Opus audiobooks.** `.opus`, `.ogg` and `.webm` files with Opus sound now read, through libopus built into the tool. EPUB readers seldom play Opus, so a chapter split, which writes MP3, is the safe choice for these books.
- **Twice as fast on the CPU.** When a run lands on the CPU, Starlign now picks the fp32 model on its own. If that file is missing or will not load, it goes on with fp16 and tells you why.

## What it does

```mermaid
flowchart LR
  sound[Audiobook] --> tool[Starlign]
  book[EPUB] --> tool
  tool --> out["EPUB with sound and highlights"]
  tool --> note[Report]
```

One audiobook and one EPUB go in. One EPUB comes out, with the sound and the highlight times inside. A short report is written beside it.

## How it lines them up

```mermaid
flowchart TD
  sound[Read the audiobook] --> net[MMS speech net]
  net --> scores[Letter scores]
  text[Sentences from the EPUB] --> match[Match letters to the speech]
  scores --> match
  match --> clocks[SMIL clocks]
  match --> choice{Split on?}
  choice -->|Yes| files[MP3 files]
  choice -->|No| copy[Sound file copied as it was]
  clocks --> packed[One EPUB]
  files --> packed
  copy --> packed
  match --> report[Report]
```

The speech net is fetched only when you ask. CUDA is used when that add-on loads. Otherwise the same build runs on the CPU. Other GPUs work through WebGPU when you pick it. With no split, the sound file is copied. A split makes one MP3 for each lined-up chapter, and ffmpeg is fetched when it is missing.

```mermaid
flowchart TD
  report[Report beside the EPUB]
  report --> skipped[Skipped chapters]
  report --> guessed[Guessed sentences]
  report --> past[Clips past the sound file]
```

Skipped chapters were not read aloud, or had no match. A guessed sentence was timed between its neighbors. A clip past the sound file is a highlight that runs longer than the file which holds it.

<img src="docs/options.png" width="720" alt="The Starlign window with sentence or word choice, gap, split, report, and device.">

## Speech net

The net is MMS-300M, in ONNX. It was trained on speech in over a thousand languages, and it writes 31 Latin letters. Text in other scripts, such as Russian, is turned into Latin letters before matching. The weights are not in this tree. They are CC-BY-NC 4.0. The tool fetches them only when you ask, and it says so. In the window, "Download the model if it is missing" starts on. From the shell, pass `--download`.

For a machine with no network, or to fetch it only once, the [models release](https://github.com/tpqwz/Starlign/releases/tag/models) holds both copies, `mms-fp32.onnx` and `mms-fp16.onnx`. Put them in a folder named `models` beside the tool. That release has the license and the credits.

The device choice is Auto, CPU, CUDA, or WebGPU:

- **Auto** uses CUDA when that ONNX Runtime add-on loads from the folder beside the tool. Otherwise it uses the CPU.
- **WebGPU** runs on any GPU through Vulkan, Direct3D 12, or Metal. Its add-on is in the `-webgpu` zip. Auto does not pick it, because a software graphics driver can look like a GPU and run far slower than the CPU.
- CUDA is not in the zip. To add it, take the libraries from the ONNX Runtime 1.32 GPU download.

There are two copies of the net. The fp16 copy (about 630 MB) is the main one and suits a GPU. The fp32 copy (about 1.3 GB) runs twice as fast on a CPU. It sits beside the fp16 copy as `mms-fp32.onnx`. When a run lands on the CPU:

- If `mms-fp32.onnx` is there, Starlign uses it.
- If it is missing and downloads are on, Starlign fetches it first, then uses it.
- If it is missing and downloads are off, or it will not load, or it fails partway, Starlign goes on with fp16 and says why.

A model you pass with `--model`, or pick in the window, is always used as it is.

## What you get

An EPUB with the overlay and the sound inside. A report sits beside it and names skipped chapters, guessed sentences, and any clip that runs past its sound file. Times are by sentence, or by word if you ask. The window starts on sentences, and on Chapter split: one sound file for each lined-up chapter. Older read-aloud players follow the highlight more steadily that way. The split follows the EPUB, not chapter marks in the sound file. The shell keeps one sound file unless you pass `--split-chapters`, `--split-seconds`, or `--split-parts`.

## Tests

Besides the unit tests (66 pass), Starlign is checked against books that already have hand-made timings. The pairs come from [r4victor/synclibrivox](https://github.com/r4victor/synclibrivox), which matches Project Gutenberg texts to LibriVox recordings. A sentence counts as paired when Starlign and the reference start at the same place in the text. The error is how far apart the two start times are.

| Book | Sentences checked | Paired | Typical error (median) | Within 1 s | Worst |
|---|---|---|---|---|---|
| Civil Disobedience | 336 | all | 0.38 s | 98% | 3.4 s |
| The Metamorphosis | 949 | 99.5% | 0.32 s | 99.3% | 2.0 s |

Starlign starts each highlight about 0.3 to 0.4 s early on purpose, so a sentence is not clipped at its first sound. That is most of the error you see above.

One full book was run as well: *A Human History of Emotion*, 11.6 hours of m4b with its EPUB. All 5,262 sentences got a time: 5,141 matched, 121 guessed between their neighbors, and none were left out. The chapters follow one another with no gaps, and each scores between 0.90 and 1.00. The finished EPUB is 336 MB.

Opus was checked the same way. The first 10 minutes of Civil Disobedience, turned into Opus, paired every sentence and gave the same 94% within 1 s as the MP3. Opus in WebM reads too.

### Other languages

Other languages were checked against the [ReadBeyond samples](https://readbeyond.it/ebooks.html): EPUBs with LibriVox sound and timings already inside. Starlign got the bare book and the sound, and its times were set against ReadBeyond's. The first four books were run whole, and the rest for their first 30 minutes.

| Language | Book | Lines checked | Paired | Typical error (median) | Within 1 s | Worst |
|---|---|---|---|---|---|---|
| English | The Curious Case of Benjamin Button | 1,250 | 96.6% | 0.47 s | 93.9% | 3.6 s |
| Italian | La Volpe | 676 | all | 0.50 s | 98.4% | 14.4 s |
| Polish | Monachomachia | 876 | 98.1% | 0.35 s | 99.5% | 2.9 s |
| Russian | Ангелочек | 852 | all | 0.52 s | 91.5% | 6.4 s |
| Danish | Udvalgte Danske Eventyr | 718 | 99.4% | 0.47 s | 98.5% | 2.2 s |
| Dutch | Willem Tell | 503 | 99.0% | 0.27 s | 97.0% | 1.9 s |
| French | Le Tour du monde en quatre-vingts jours | 733 | 99.5% | 0.27 s | 98.6% | 2.0 s |
| German | Der abenteuerliche Simplicissimus | 560 | 97.9% | 0.33 s | 98.0% | 1.7 s |
| Portuguese | A Mão e a Luva | 655 | 98.2% | 0.45 s | 97.5% | 2.4 s |
| Spanish | El Capitán Veneno | 672 | 99.4% | 0.31 s | 94.6% | 4.1 s |
| Swedish | Göteborgsflickor och andra historier | 575 | 99.0% | 0.35 s | 99.3% | 2.1 s |

The Italian worst case is the book's first line. ReadBeyond starts it at 0:00, over the LibriVox opening words, and Starlign starts it 14 s later, when the reader gets to it. Every other line in that book is within 1.7 s. All eleven were run again on the final build, with the digit rule and the skip titles in each language. The English, Italian, Polish, Russian, Danish, Dutch, German, and Swedish books scored the same. French, Portuguese, and Spanish improved a little, because the skip titles now catch their front matter.

## Speed

Measured on 10 minutes of audio, on a Xeon Gold 6240 with 18 cores. Speed is how many seconds of audio are done for each second of work. Every row gave the same timings, so these settings change speed and not the result.

| Model file | Threads | Batch | Speed | Memory |
|---|---|---|---|---|
| fp16 (the one that is fetched) | 8 | 1 | 5.6x | 4.6 GB |
| fp16 | 12 | 1 | 6.5x | 4.6 GB |
| fp16 | 18 | 1 | 6.6x | 4.6 GB |
| fp16 | 18 | 2 | 5.9x | 4.8 GB |
| fp16 | 18 | 4 | 6.7x | 7.4 GB |
| **fp32** | 18 | 1 | **13.9x** | 2.8 GB |
| fp32 | 18 | 4 | 12.8x | 5.3 GB |

- More cores help, with less gain after about 12. By default ONNX Runtime uses one thread per core. `--threads N` overrides that.
- Batching does not help on the CPU, so `--batch` stays at 1. It may matter more on a GPU.
- **On a CPU, the fp32 model runs about twice as fast as fp16 and uses less memory.** The CPU has no fast fp16 math, so it converts as it goes. Starlign uses fp32 by itself whenever a run lands on the CPU. See [Speech net](#speech-net).
- The int8 model does not load here. ONNX Runtime's CPU build lacks an operation it needs.

### WebGPU

WebGPU has so far been run only on lavapipe, a software Vulkan driver that uses the CPU, so its speed there (0.13x) says nothing about a real GPU. What it does show is that the WebGPU path gives the same answers: the letter it ranks first matches the CPU's on 99.2% of sound frames. A GPU uses the fp16 model. Reports from real AMD, Intel, or Apple GPUs are welcome.

## Downloads

Built tools are on the [alpha release](https://github.com/tpqwz/Starlign/releases/tag/alpha), for Linux and Windows. Take what you need:

| File | What is in it | Take it when |
|---|---|---|
| `starlign-<system>.zip` | The tool and ONNX Runtime 1.32 | You use the CPU, or an NVIDIA card (add the CUDA libraries to `lib/`) |
| `starlign-<system>-webgpu.zip` | The same, plus the WebGPU add-on (about 7 MB more on Linux) | You want an AMD, Intel, or Apple GPU |
| `mms-fp32.onnx`, `mms-fp16.onnx` on the [models release](https://github.com/tpqwz/Starlign/releases/tag/models) | The speech net | You want it without a download at run time. Put it in a `models` folder beside the tool |

The speech model is never in the tool zips, because it is large and its license is non-commercial. See [Speech net](#speech-net).

## Build

You need Rust, a C compiler, and CMake. CMake builds libopus, the Opus decoder, into the tool. From `starlign/`:

```bash
cargo build --release --locked
```

For your own runs, `cargo build --profile fast` gives an optimized tool that rebuilds in about 2 seconds after an edit, where a release build takes about 45. It skips the whole-program pass. Alignment runs just as fast, and the speech net runs in ONNX Runtime either way.

Pull requests are checked with `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` on Linux, and with `cargo test` on Windows. Run those first and the check passes.

Linux cannot link a Mac build. See [docs/macos.md](docs/macos.md). A Mac has no NVIDIA CUDA; the Apple GPU works through WebGPU. A push to main makes GitHub build Linux and Windows, and attach the zips to the alpha release. There is no Mac zip for now, so Macs build from source.

This tree holds the source. The built tools are not kept here.

## Sharing

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The anchor fit, and the skip rules for spine items that are not read aloud, follow Storyteller's MIT aligner in `libraries/align`.

This page is in Anglish.
