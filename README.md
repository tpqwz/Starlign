# Starlign

<img src="docs/window.png" width="720" alt="The Starlign window. Split is Chapter, and the queue is empty.">

This is alpha. The tool is early, and it may still shift.

Starlign lines up an audiobook with an EPUB and writes an EPUB 3 media overlay. With no split, the sound is put in as it was. A split makes each chapter file into MP3. ffmpeg is fetched when it is missing, if you ask. It is not in the release zip. ffmpeg is GPL. The build also holds LAME, which is LGPL.

One Rust tool does the work. A window opens when you start it. The same tool also runs from the shell as `run`, `emit`, or `align`.

The window holds audiobook-and-EPUB pairs and runs them one after another. The book must already be an EPUB.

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

## What you get

An EPUB with the overlay and the sound inside. A report sits beside it and names skipped chapters, guessed sentences, and any clip that runs past its sound file. Times are by sentence, or by word if you ask. The window starts on sentences, and on Chapter split: one sound file for each lined-up chapter. Older read-aloud players follow the highlight more steadily that way. The split follows the EPUB, not chapter marks in the sound file. The shell keeps one sound file unless you pass `--split-chapters`, `--split-seconds`, or `--split-parts`.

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
