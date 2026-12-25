The speech model Starlign uses, for offline installs. The tool zips stay small and do not include it. Starlign can also fetch it from Hugging Face when you ask (`--download`, or "Download the model if it is missing" in the window).

Put both files in a folder named `models` beside the `starlign` program:

- `mms-fp32.onnx` (1.3 GB): used on the CPU, where it runs about twice as fast.
- `mms-fp16.onnx` (630 MB): used on a GPU, and on the CPU if fp32 is missing.

You only need fp16 on a machine that always uses a GPU.

## License

These weights are **not** under Starlign's MIT license. They are licensed [CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): you may share and adapt them for non-commercial use, with credit.

- MMS-300M by Meta AI, from [Scaling Speech Technology to 1,000+ Languages](https://arxiv.org/abs/2305.13516), as the forced-alignment checkpoint in torchaudio.
- Converted to Hugging Face Transformers by Mahmoud Ashraf: [MahmoudAshraf/mms-300m-1130-forced-aligner](https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner).
- Converted to ONNX by [onnx-community/mms-300m-1130-forced-aligner-ONNX](https://huggingface.co/onnx-community/mms-300m-1130-forced-aligner-ONNX). These files are its `onnx/model.onnx` and `onnx/model_fp16.onnx`, renamed and otherwise unchanged.
