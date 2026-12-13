<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
    <img src="./assets/hero-light.svg" width="100%" alt="NVIDIA Cosmos-Embed1 and EGM-4B on Apple Silicon: hybrid Core AI ANE + GPU embeddings and MLX 4-bit visual grounding">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Apple_Silicon-M3_Max_48_GB-000000?style=flat&logo=apple&logoColor=white" alt="Apple Silicon M3 Max">
  <img src="https://img.shields.io/badge/runtimes-Core_AI_ANE%2BGPU_%7C_MLX_4bit-0969da?style=flat" alt="Core AI ANE plus GPU and MLX 4-bit">
  <img src="https://img.shields.io/badge/weights-zero_CUDA_%C2%B7_zero_pickle-1a7f37?style=flat" alt="Zero CUDA and zero pickle">
  <a href="https://huggingface.co/alexpospekhov"><img src="https://img.shields.io/badge/Hugging_Face-2_Vision_Ports-ffd21e?style=flat&logo=huggingface&logoColor=000" alt="Hugging Face Vision Ports"></a>
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#live-visual-grounding-output">Live output</a> ·
  <a href="#porting-techniques">Techniques</a> ·
  <a href="#what-failed">What failed</a> ·
  <a href="#licenses">Licenses</a>
</p>

# NVIDIA Cosmos-Embed1 and EGM-4B on Apple Silicon

Native Apple Silicon ports of two NVIDIA physical vision and visual grounding models: Cosmos-Embed1-448p for video-text physical anomaly retrieval and EGM-4B for grounded visual reasoning with bounding-box coordinates. Both packages run locally on Apple Silicon with zero CUDA extensions, zero pickle weight files, and no `trust_remote_code` execution.

Cosmos-Embed1-448p splits cleanly across Apple Silicon hardware: its text encoder runs 100% on the 16-core Apple Neural Engine in 3.0 ms with 0% GPU usage, while its 448p spatiotemporal vision tower runs on Apple Core AI Metal GPU in 376.0 ms. EGM-4B runs in 4-bit Apple MLX at 30 to 40 tok/s, cutting peak Metal memory by 32% vs BF16 while holding 0.001629 mean KL divergence across 455,808 next-token logprobs.

## Models

All measurements were recorded synchronously on one MacBook Pro (Mac15,9, Apple M3 Max, 40-core GPU, 16-core h15c ANE, 48 GB unified memory) running macOS 27.3 RC, Core AI 1.0 GA (build 3610.5.4), MLX 0.32.5, and mlx-vlm 0.8.4.

| Model | Target runtime | Size (MB) | Latency / speed | FP64 cosine |
| --- | --- | ---: | ---: | ---: |
| [Cosmos-Embed1-448p](./model-cards/Cosmos-Embed1-448p-Apple-Silicon-CoreAI/README.md) | ANE Text + GPU Vis | 2,357.9 | 3.0 / 376.0 ms | 0.999975 |
| [EGM-4B](./model-cards/EGM-4B-Apple-Silicon-MLX/README.md) | MLX 4-bit GPU | 4,191.0 | 30-40 tok/s | 0.999718 |

Cosmos-Embed1-448p text embeddings match upstream PyTorch FP32 at 0.999994 cosine and 49.04 dB SNR on 100% ANE, while the 448p vision tower matches FP32 at 0.999975 cosine and 43.01 dB SNR on Core AI Metal GPU. EGM-4B MLX 4-bit uses 6.68 GB peak Metal memory (down 32% from 9.77 GB BF16) with 3/3 top-1 token match across 3 grounding prompts (per-prompt KL 0.00158, 0.00210, and 0.00121; 27.90 dB logprob SNR).

## Quickstart

Clone this repository for the standalone runners in [examples/](./examples/), pull either package with the `hf` CLI, and verify offline checksums with SHA256SUMS.

```zsh
git clone https://github.com/alexpospekhov/cosmos-egm-apple-silicon.git
cd cosmos-egm-apple-silicon
hf download alexpospekhov/EGM-4B-Apple-Silicon-MLX --local-dir ./EGM-4B-Apple-Silicon-MLX
(cd ./EGM-4B-Apple-Silicon-MLX && shasum -a 256 -c SHA256SUMS)
python3 ./examples/run_egm4b_mlx.py \
  --model-dir ./EGM-4B-Apple-Silicon-MLX \
  --image ./assets/showcase-egm4b-nasa-grounding.png \
  --prompt "Please provide the bounding box coordinate of the region this sentence describes: the main chart."
```

```zsh
hf download alexpospekhov/Cosmos-Embed1-448p-Apple-Silicon-CoreAI --local-dir ./Cosmos-Embed1-448p-Apple-Silicon-CoreAI
(cd ./Cosmos-Embed1-448p-Apple-Silicon-CoreAI && shasum -a 256 -c SHA256SUMS)
USE_OS_COREAI=1 python3 ./examples/run_coreai_model.py \
  ./Cosmos-Embed1-448p-Apple-Silicon-CoreAI/text_fp16_ane.h15c.aimodelc \
  --compute ane
USE_OS_COREAI=1 python3 ./examples/run_coreai_model.py \
  ./Cosmos-Embed1-448p-Apple-Silicon-CoreAI/vision_v2_fp16_gpu.h15c.aimodelc \
  --compute gpu
```

Prerequisites: Apple Silicon Mac tested on M3 Max 48 GB under macOS 27.3 RC, Python 3.12 with mlx-vlm 0.8.4 (macOS 15+, 16 GB+ unified memory for EGM-4B) or coreai-core 1.0.0 (precompiled for M3 Max h15c on macOS 27.3+ for Cosmos-Embed1 `.h15c.aimodelc` bundles).

## Live visual grounding output

### Public-domain NASA cleanroom grounding: EGM-4B (MLX 4-bit)

Run end-to-end on public-domain NASA Kennedy Space Center cleanroom photograph `KSC-20160308-PH-SWW01_0027` using the official NVIDIA referring-expression prompt format. EGM-4B MLX 4-bit localizes 4/4 non-overlapping targets cleanly at 24.3 tok/s mean decode speed (range 13.8 to 34.1 tok/s across 4 longer referring-expression queries, vs 30.0 to 40.0 tok/s on shorter document prompts) with zero pickle files and zero remote code.

<p align="center">
  <img src="./assets/showcase-egm4b-nasa-grounding.png" width="100%" alt="Live EGM-4B MLX 4-bit visual grounding on a public-domain NASA KSC cleanroom photograph locating four targets">
</p>

## Porting techniques

1. Hybrid ANE plus GPU tower placement for Cosmos-Embed1: isolating the compact text tower on 100% ANE (3.0 ms) and specializing the heavy 448p spatiotemporal vision tower on Metal GPU (376.0 ms) keeps query embedding latency negligible without triggering ANE vision stalls.
2. Explicit ImageNet normalization buffer restoration: restoring non-persistent `normalization_mean` and `normalization_std` buffers before tracing eliminates silent NaN vision embeddings introduced under `transformers` 5.27.0 meta initialization.
3. Standard MLX 4-bit safetensors packaging for EGM-4B: quantizing the Qwen3-VL-4B-Thinking derived checkpoint to 4-bit MLX preserves exact next-token logprob alignment (0.001629 mean KL across 455,808 logprobs) while fitting comfortably on 16 GB Apple Silicon Macs.

## What failed

- `transformers` 5.27.0 meta-init buffer zeroing: non-persistent `normalization_mean` and `normalization_std` buffers in Cosmos-Embed1 silently initialized to zero during upstream load, causing division-by-zero NaNs across all vision embeddings until restored explicitly before Core AI export.
- End-to-end wall latency of `<think>` grounding: because upstream EGM-4B emits chain-of-thought `<think>` tokens before final JSON coordinates, total grounding latency spans 5.61 to 10.96 s per query despite 30.0 to 40.0 tok/s token generation speed.
- Host-side Cosmos text embeddings: `text_fp16_ane.h15c.aimodelc` expects FP16 `inputs_embeds` (`[1, 64, 768]`) from the upstream token embedding table in `nvidia/Cosmos-Embed1-448p-anomaly-detection`.
- Single-device ANE placement for Cosmos vision: compiling the 1.0B EvaViTG vision tower for ANE failed offline ANE compilation (`ANECCompileOffline`); placing the 448p vision branch on Core AI Metal GPU compiles in 46.8 s at 0.999975 cosine and 43.01 dB SNR.

## Licenses

Each converted weight package retains the exact license of its upstream NVIDIA checkpoint:

- Apache 2.0: `EGM-4B` (built on `Qwen/Qwen3-VL-4B-Thinking`)
- NVIDIA Open Model License: `Cosmos-Embed1-448p-anomaly-detection`

All original model architectures, training corpora, and base weights belong to NVIDIA Corporation and their respective authors. Scripts and benchmarks in this repository are licensed under [Apache-2.0](LICENSE).
