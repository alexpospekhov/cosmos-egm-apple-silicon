---
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
base_model: nvidia/Cosmos-Embed1-448p-anomaly-detection
base_model_relation: quantized
pipeline_tag: feature-extraction
library_name: coreai
language:
  - en
tags:
  - coreai
  - aimodel
  - apple-silicon
  - ane
  - on-device
  - multimodal-embedding
  - anomaly-detection
  - cosmos
thumbnail: https://huggingface.co/alexpospekhov/Cosmos-Embed1-448p-Apple-Silicon-CoreAI/resolve/main/assets/thumbnail.png
---

# Cosmos-Embed1-448p anomaly detection on Apple Silicon

<p align="center">
  <a href="https://github.com/alexpospekhov/cosmos-egm-apple-silicon">GitHub Code &amp; Scripts</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-cosmos-and-egm-on-apple-silicon-6b1e414471bfb89b06eb88f0">HF Collection</a> |
  <a href="https://huggingface.co/nvidia/Cosmos-Embed1-448p-anomaly-detection">Base Model</a> |
  <a href="https://huggingface.co/papers/2301.12597">Paper (arXiv:2301.12597)</a>
</p>

Hybrid Apple Core AI conversion of [nvidia/Cosmos-Embed1-448p-anomaly-detection](https://huggingface.co/nvidia/Cosmos-Embed1-448p-anomaly-detection), a 1.20B parameter EvaViTG 448p vision encoder with QFormer plus text encoder for industrial visual anomaly retrieval. The text tower runs 100% on the 16-core Apple Neural Engine at 3.01 ms median latency with 0% GPU usage, while the 1.0B vision branch runs on Apple Silicon Metal GPU.

<img class="block dark:hidden" src="./assets/chart-cosmos-hybrid-light.svg" alt="Cosmos-Embed1-448p hybrid 100% ANE text tower (3.01 ms) and Metal GPU 448p vision tower (376.0 ms) on M3 Max" />
<img class="hidden dark:block" src="./assets/chart-cosmos-hybrid-dark.svg" alt="Cosmos-Embed1-448p hybrid 100% ANE text tower (3.01 ms) and Metal GPU 448p vision tower (376.0 ms) on M3 Max" />

<img class="block dark:hidden" src="./assets/chart-placement-overview-light.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />
<img class="hidden dark:block" src="./assets/chart-placement-overview-dark.svg" alt="12-Model Apple Silicon placement, latency, and FP64 parity overview" />

## What changed during porting

1. Fixed a silent NaN bug triggered by transformers 5.27.0 meta-initialization on `persistent=False` buffers where normalization_mean and normalization_std were zeroed during load. Restoring standard ImageNet normalization constants recovered 0.999975 cosine parity.
2. Split text and vision branches into separate static Core AI graphs so text queries execute on ANE with zero Metal GPU contention.
3. Replaced einops calls and removed deprecated transformers pruning imports with pure PyTorch ops prior to coreai-torch 0.4.4 export.

## Measured benchmarks on M3 Max

Recorded synchronously on Apple M3 Max (48 GB unified memory, macOS 27.3 RC) with coreai-build 3610.5.4 and verified against an independent IEEE-754 double-precision FP64 oracle across 768-dimensional embeddings.

| Branch | Target | Size (MB) | Median (ms) | FP64 cosine |
| --- | --- | ---: | ---: | ---: |
| Text encoder | ANE FP16 | 171.8 | 3.01 | 0.999994 |
| Vision 448p + QFormer | GPU FP16 | 2,186.1 | 376.00 | 0.999975 |

Best-case p10 latency is 2.62 ms for Text ANE (1 fused ANE region, 49.04 dB SNR) and 345.51 ms for Vision 448p GPU (43.01 dB SNR, 46 MB IOAccelerator, 0 B swap).

## Quickstart

```zsh
hf download alexpospekhov/Cosmos-Embed1-448p-Apple-Silicon-CoreAI --local-dir ./Cosmos-Embed1-448p-Apple-Silicon-CoreAI
cd ./Cosmos-Embed1-448p-Apple-Silicon-CoreAI
shasum -a 256 -c SHA256SUMS
```

```python
import asyncio
from coreai.runtime import AIModel, SpecializationOptions, ComputeUnitKind

async def load_hybrid():
    # Precompiled .h15c.aimodelc bundles bake AOT ANE regions into MPSGraph;
    # fall back to GPU specialization options if direct neural_engine() load fails.
    gpu_opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
    try:
        ane_opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
        txt = await AIModel.load("text_fp16_ane.h15c.aimodelc", specialization_options=ane_opts)
    except RuntimeError:
        txt = await AIModel.load("text_fp16_ane.h15c.aimodelc", specialization_options=gpu_opts)
    vis = await AIModel.load("vision_v2_fp16_gpu.h15c.aimodelc", specialization_options=gpu_opts)
    print("Loaded hybrid ANE text + GPU vision Cosmos-Embed1")

asyncio.run(load_hybrid())
```

Run with USE_OS_COREAI=1 on M3 Max h15c, macOS 27.3+, and coreai-core 1.0.0. The text graph takes Float16 inputs_embeds [1, 64, 768] and attention_mask [1, 64] to emit text_proj [1, 768], while the vision graph takes Float16 frame_rgb [1, 3, 448, 448] to emit visual_proj [1, 768]. Standalone runners, benchmarks, and sibling ports live in [cosmos-egm-apple-silicon](https://github.com/alexpospekhov/cosmos-egm-apple-silicon).

## Limitations and what failed

- Compiling the 1.0B EvaViTG vision tower for the Apple Neural Engine failed offline ANE compilation when ANECCompileOffline exceeded compiler limits; running the 448p vision branch on Metal GPU compiles cleanly at 43.01 dB SNR.
- Input resolution is static at 448x448.
- `text_fp16_ane.h15c.aimodelc` expects host-side FP16 `inputs_embeds` (`[1, 64, 768]`); supply the token embedding table from [nvidia/Cosmos-Embed1-448p-anomaly-detection](https://huggingface.co/nvidia/Cosmos-Embed1-448p-anomaly-detection) when encoding raw text strings.
- Ships compiled Core AI .h15c.aimodelc packages, tokenizer JSON, and `vocab.txt` only; zero pickle files.

## Credits and license

Original model and trained weights by NVIDIA Corporation ([nvidia/Cosmos-Embed1-448p-anomaly-detection](https://huggingface.co/nvidia/Cosmos-Embed1-448p-anomaly-detection)), governed by the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).

```bibtex
@misc{nvidia2026cosmosembed1,
  title  = {Cosmos-Embed1: Multimodal representation learning for physical AI},
  author = {NVIDIA Cosmos Team},
  year   = {2026},
  url    = {https://huggingface.co/nvidia/Cosmos-Embed1-448p-anomaly-detection}
}
```
