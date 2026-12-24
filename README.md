# Starlign

<img src="docs/window.png" width="720" alt="The Starlign window. Split is Chapter, and the queue is empty.">

This is alpha. The tool is early, and it may still shift.

Starlign lines up an audiobook with an EPUB and writes an EPUB 3 media overlay. With no split, the sound is put in as it was. A split makes each chapter file into MP3. ffmpeg is fetched when it is missing, if you ask. It is not in the release zip. ffmpeg is GPL. The build also holds LAME, which is LGPL.

One Rust tool does the work. A window opens when you start it. The same tool also runs from the shell as `run`, `emit`, or `align`.

The window holds audiobook-and-EPUB pairs and runs them one after another. The book must already be an EPUB.

## New in this update

- **Long audiobooks now work.** A full run on an 11.6 hour m4b and its EPUB used to stop with "unexpected end of bitstream". Some m4b files carry a short AAC header that the sound reader refused. Starlign now mends it, and the run goes through.
- **The window opens on Wayland.** It used to say "DISPLAY is not set". Both X11 and Wayland work now.
- **No more crash on CPU-only machines.** ONNX Runtime 1.22 could abort when it found no GPU. That is fixed.
- **Honest device report.** Starlign said "cuda" on machines where CUDA had failed to load. It now says "cpu" when it runs on the CPU.
- **Scratch file is safe.** The decoded sound used to go to `/tmp`, which is held in memory on many Linux systems, and a long book could fill it. It now sits beside your output, and it is removed if a run fails.
- **Use all your cores.** The old cap of 16 threads is gone. New flags `--threads` and `--batch` are on `run` and `emit`. See [Speed](#speed).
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

The speech net is fetched only when you ask. CUDA is used when that add-on loads. Otherwise the same build runs on the CPU. A Mac build is CPU-only. With no split, the sound file is copied. A split makes one MP3 for each lined-up chapter, and ffmpeg is fetched when it is missing.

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

The net is MMS-300M, in ONNX, with 31 Latin letters. It was made for English books. The weights are not in this tree. They are CC-BY-NC 4.0. The tool fetches them only when you ask, and it says so. In the window, "Download the model if it is missing" starts on. From the shell, pass `--download`.

CUDA is used when that ONNX Runtime add-on loads from the folder beside the tool. Otherwise the same build runs on the CPU. A Mac build is CPU-only.

There are two copies of the net. The fp16 copy (about 630 MB) is the main one and suits a GPU. The fp32 copy (about 1.3 GB) runs twice as fast on a CPU. It sits beside the fp16 copy as `mms-fp32.onnx`. When a run lands on the CPU:

- If `mms-fp32.onnx` is there, Starlign uses it.
- If it is missing and downloads are on, Starlign fetches it first, then uses it.
- If it is missing and downloads are off, or it will not load, or it fails partway, Starlign goes on with fp16 and says why.

A model you pass with `--model`, or pick in the window, is always used as it is.

## What you get

An EPUB with the overlay and the sound inside. A report sits beside it and names skipped chapters, guessed sentences, and any clip that runs past its sound file. Times are by sentence, or by word if you ask. The window starts on sentences, and on Chapter split: one sound file for each lined-up chapter. Older read-aloud players follow the highlight more steadily that way. The split follows the EPUB, not chapter marks in the sound file. The shell keeps one sound file unless you pass `--split-chapters`, `--split-seconds`, or `--split-parts`.

## Tests

Besides the unit tests (56 pass), Starlign is checked against books that already have hand-made timings. The pairs come from [r4victor/synclibrivox](https://github.com/r4victor/synclibrivox), which matches Project Gutenberg texts to LibriVox recordings. A sentence counts as paired when Starlign and the reference start at the same place in the text. The error is how far apart the two start times are.

| Book | Sentences checked | Paired | Typical error (median) | Within 1 s | Worst |
|---|---|---|---|---|---|
| Civil Disobedience | 336 | all | 0.38 s | 98% | 3.4 s |
| The Metamorphosis | 949 | 99.5% | 0.32 s | 99.3% | 2.0 s |

Starlign starts each highlight about 0.3 to 0.4 s early on purpose, so a sentence is not clipped at its first sound. That is most of the error you see above.

One full book was run as well: *A Human History of Emotion*, 11.6 hours of m4b with its EPUB. All 5,262 sentences got a time: 5,141 matched, 121 guessed between their neighbors, and none were left out. The chapters follow one another with no gaps, and each scores between 0.90 and 1.00. The finished EPUB is 336 MB.

Not tested yet: languages other than English, and audio that is not MP3 or AAC. The Opus format is accepted by file name but cannot be read yet. Pairs of books in other languages are next on the list.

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

Support for GPUs other than NVIDIA, through WebGPU (Vulkan, Direct3D, Metal), is planned. It needs a newer ONNX Runtime.

## Build

From `starlign/`:

```bash
cargo build --release --locked
```

Linux cannot link a Mac build. See [docs/macos.md](docs/macos.md). A push to main makes GitHub build Linux, Windows, and both kinds of Mac, and attach the zips to the alpha release. Each zip has ONNX Runtime 1.22 beside the tool. The speech weights are not in the zip. CUDA is not in the zip.

This tree holds the source. The built tools are not kept here.

## Sharing

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The anchor fit, and the skip rules for spine items that are not read aloud, follow Storyteller's MIT aligner in `libraries/align`.

This page is in Anglish.
