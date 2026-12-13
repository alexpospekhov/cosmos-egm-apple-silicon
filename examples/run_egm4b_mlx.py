#!/usr/bin/env python3
"""Standalone Apple MLX 4-bit visual grounding runner for NVIDIA EGM-4B."""
import argparse, time
from pathlib import Path
import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


def main():
    p = argparse.ArgumentParser(description="Run NVIDIA EGM-4B 4-bit visual grounding in Apple MLX")
    p.add_argument("--model-dir", type=Path, required=True, help="Path to EGM-4B-Apple-Silicon-MLX directory")
    p.add_argument("--image", type=Path, required=True, help="Path to input image")
    p.add_argument("--prompt", type=str, default="Please provide the bounding box coordinate of the region this sentence describes: the main chart.")
    p.add_argument("--max-tokens", type=int, default=512)
    args = p.parse_args()

    model, processor = load(str(args.model_dir))
    config = load_config(str(args.model_dir))
    formatted = apply_chat_template(processor, config, args.prompt, num_images=1)
    t0 = time.perf_counter()
    out = generate(model, processor, formatted, [str(args.image)], max_tokens=args.max_tokens, temperature=0.0, verbose=False)
    dt = time.perf_counter() - t0
    print(f"[{dt:.2f}s | {getattr(out, 'generation_tps', 0.0):.1f} tok/s | peak {mx.get_peak_memory()/1e9:.2f} GB]\n")
    print(out.text if hasattr(out, "text") else str(out))


if __name__ == "__main__":
    main()
