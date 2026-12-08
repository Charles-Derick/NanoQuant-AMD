# Benchmark results

**Hardware and scope.** RX 9060 XT (gfx1200), Ubuntu 24.04 WSL2, ROCm 7.2.1, original Qwen3-0.6B-Base and BF16 activations. Each row is one measured process from the V2 experiments. Whole-model VRAM numbers are Torch peak allocated bytes. MB and GB are decimal. Compressed size includes the sealed manifest and tokenizer. Dense size is the original Safetensors file.

| Model | Size (MB) | Bits/parameter | Peak inference VRAM (GB) | Decode (tokens/s) | Prefill (tokens/s) | Perplexity ↓ | Probes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original BF16 | 1,192.14 | 16.00 | 1.660 | 57.37 | 5,278 | 24.78 | 7/8 |
| 2-bit smoke | 410.40 | 5.51 | 0.861 | 56.06 | 865 | 288,429.82 | 0/8 |
| 1-bit smoke | 382.42 | 5.13 | 0.833 | 55.67 | 1,173 | 4,986.03 | 2/8 |
| 2-bit tuned | 410.41 | 5.51 | 0.861 | 59.04 | 1,158 | 310.70 | 3/8 |


The 1-bit smoke artifact saved 67.9% of storage and 49.8% of peak Torch inference VRAM. The tuned 2-bit artifact saved 65.6% and 48.1%, and compressed in 189.16 seconds with 3.34 GB peak host RSS and 4.21 GB peak Torch VRAM. The 2-bit smoke and 1-bit smoke passes took 84.53 and 61.72 seconds. All three compressed 28 blocks and 196 projections.

The tuned 2-bit pilot reduced smoke perplexity from 288,429.82 to 310.70 at essentially the same sealed size. Its score remained 12.5× above the dense baseline. The packed and portable backend results had similar severe degradation. The eight local probes are small controls that include factual, arithmetic, reasoning and coding completions. This benchmark provides no evidence of quality parity with the original.

## Conditions and validation

- Decode and prefill use a warmed 160-token prompt and 24 generated tokens. Greedy generation and a fixed seed were used. Load and first-token measurement are separately recorded.
- WikiText-2 perplexity scores 8,191 held-out tokens using 256-token windows. Calibration uses only the corresponding train split.
- Three matched HIP/reference traces were exact for first and last Q-projection samples and the final logits on a fixed six-token input. Each native evaluation recorded 55,272 packed factor launches. Numeric trace parity applies to the sampled tensors, and aggregate reference perplexity can differ slightly.
- A separate release-checkout smoke matched all greedy tokens for two 1-bit prompts. For the tuned 2-bit artifact, the 149-token prompt matched and the six-token prompt diverged on generated token five. Exact sampled tensor parity therefore does not imply identical multi-step generation on all inputs.
- The packer, checkpoint resume, explicit backend selection, native generation and loopback streaming were exercised in the V2 experiments and public candidate integration. Benchmark values above are rechecked measurements from the V2 runs.
- Projection tests used synchronized GPU events with six warmup calls and five samples. LDS remained the default because Wave32 had mixed results. WSL hardware-counter profiling was unavailable.

[Machine-readable aggregate](data/benchmark-summary.json) · [Reproduction commands](reproduce.md) · [Limitations](limitations.md)
