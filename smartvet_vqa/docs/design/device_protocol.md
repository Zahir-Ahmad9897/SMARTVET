# On-device measurement protocol (fix for "no phone measurements")

Only numbers measured this way may be called device results. Kaggle CPU numbers are a reference only.

1. Phone: Android, 6 GB RAM or more. Record model, chipset, Android version, battery %, room temperature.
2. Perception: run `sign_bottleneck_int8.onnx` with onnxruntime-android (CPU, 4 threads). 10 warm-up runs, then 100 timed runs at 320 px.
3. Decoder: Qwen3-0.6B GGUF Q8_0 (and Q4_K_M) with the llama.cpp Android build; report prompt-processing and generation tokens/s for a 64-token answer.
4. Report median and p90 latency (ms), peak RAM (Android Studio profiler), file size (MB), battery drop over 100 runs.
5. Check that phone predictions match the Kaggle ONNX predictions on the same 64 images.
