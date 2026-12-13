---
license: apache-2.0
base_model: nvidia/EGM-4B
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: mlx
language:
  - en
tags:
  - mlx
  - apple-silicon
  - on-device
  - visual-grounding
  - multimodal
  - qwen3-vl
  - 4-bit
thumbnail: https://huggingface.co/alexpospekhov/EGM-4B-Apple-Silicon-MLX/resolve/main/assets/showcase-egm4b-nasa-grounding.png
---

# NVIDIA EGM-4B 4-bit on Apple Silicon (MLX)

<p align="center">
  <a href="https://github.com/alexpospekhov/cosmos-egm-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-cosmos-and-egm-on-apple-silicon-6b1e414471bfb89b06eb88f0">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/EGM-4B">Base Model</a>
</p>

4-bit quantized Apple Silicon MLX conversion of [nvidia/EGM-4B](https://huggingface.co/nvidia/EGM-4B), based on Qwen3-VL-4B-Thinking fine-tuned via GRPO by NVIDIA for referring-expression visual grounding. Runs on Apple Silicon unified memory via mlx-vlm with zero PyTorch or CUDA dependencies, cutting weight footprint from 9.0 GB BF16 to 4.19 GB package (4.18 GB safetensors) at 0.001629 mean KL divergence.

<img src="./assets/showcase-egm4b-nasa-grounding.png" alt="Live EGM-4B MLX 4-bit visual grounding on a public-domain NASA KSC cleanroom photograph locating four non-overlapping targets" />

## What changed during porting

1. Quantized weights to 4-bit MLX format (group size 64) using `mlx_vlm.convert`, cutting disk size from 9.0 GB BF16 to 4.19 GB package (4.18 GB safetensors) and speeding model load 2.98x (5.45 s down to 1.83 s).
2. Kept the original Qwen3-VL vision encoder configuration, chat template, and thinking delimiters unchanged for normalized bbox_2d JSON output.
3. Verified exact multimodal logprob parity against upstream BF16 across 3 grounding prompts (455,808 logprobs) using an independent IEEE-754 double-precision FP64 oracle.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (40-core GPU, 48 GB unified memory, macOS 27.3 RC) with MLX 0.32.5 and mlx-vlm 0.8.4.

| Metric | Measured value | Notes |
| --- | ---: | --- |
| Disk size | 4.19 GB | 4-bit safetensors, zero pickle |
| Model load time | 1.83 s | 2.98x faster vs 5.45 s BF16 |
| Decode speed | 30.0 to 40.0 tok/s | With thinking chain enabled |
| Peak Metal memory | 6.68 GB | Down 32% vs 9.77 GB BF16 |
| Mean KL vs BF16 | 0.001629 | 455,808 logprobs, 3/3 top-1 |

Full 455,808-element logprob cosine vs upstream BF16 is 0.999718 at 27.90 dB SNR, with per-prompt KL of 0.00158, 0.00210, and 0.00121. On public-domain NASA KSC cleanroom photograph KSC-20160308-PH-SWW01_0027 using the official referring-expression prompt format, EGM-4B locates 4/4 targets at 24.3 tok/s mean decode speed (range 13.8 to 34.1 tok/s across 4 longer referring-expression queries, vs 30.0 to 40.0 tok/s on shorter document prompts).

<img class="block dark:hidden" src="./assets/chart-placement-overview-light.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />
<img class="hidden dark:block" src="./assets/chart-placement-overview-dark.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />

## Quickstart

```zsh
hf download alexpospekhov/EGM-4B-Apple-Silicon-MLX --local-dir ./EGM-4B-Apple-Silicon-MLX
cd ./EGM-4B-Apple-Silicon-MLX
shasum -a 256 -c SHA256SUMS
```

```zsh
python3 -m mlx_vlm.generate \
  --model . \
  --image ./assets/showcase-egm4b-nasa-grounding.png \
  --prompt "Please provide the bounding box coordinate of the region this sentence describes: the main chart."
```

Standalone runners, benchmarks, and sibling ports live in [cosmos-egm-apple-silicon](https://github.com/alexpospekhov/cosmos-egm-apple-silicon).

## Limitations and what failed

- Because the upstream model emits `<think>` reasoning tokens before final JSON coordinates, end-to-end grounding latency is 5.61 to 10.96 s despite 30.0 to 40.0 tok/s decode speed.
- 4-bit quantization targets memory-constrained Macs (16 GB+ unified memory); compare against upstream BF16 when evaluating strict RefCOCO IoU margins.
- Ships safetensors weights and standard processor JSON files and `chat_template.jinja` only; zero pickle files and no `trust_remote_code` required.

## Credits and license

Original model by NVIDIA Corporation ([nvidia/EGM-4B](https://huggingface.co/nvidia/EGM-4B)), built on [Qwen/Qwen3-VL-4B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking) and licensed under Apache 2.0. This quantized derivative retains the Apache 2.0 license.

```bibtex
@misc{nvidia2026egm4b,
  title  = {EGM-4B: Grounded visual reasoning with reinforcement learning},
  author = {NVIDIA Research},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/EGM-4B}
}
```
