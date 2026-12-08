# AMD kernel port

Build with `bash kernels/build.sh`. It explicitly sets `--offload-arch=gfx1200`. The shared library's narrow C ABI receives contiguous Torch device buffers, dimensions, dtype and the current HIP stream. It checks each launch and supports FP32, FP16 and BF16 activations. The Python binding validates device, tensor geometry and inference-only use.

For decoding, each output channel is one 128-thread block with an LDS tree reduction. For prefill each block computes an 8-token by 16-output tile with 32-input chunks. It caches only the current activations and binary weight words in LDS. Both stages read packed factors from device memory, accumulate in FP32, apply input, optional latent, and output scales in the corresponding stage, and add the optional bias. The intermediate buffer has shape tokens by rank. A permanently reconstructed projection is unnecessary.

The first implementation favors portability and verification. Peak occupancy, WMMA use, register tuning, and an external GPU memory sanitizer remain open. The native tests execute on a non-default stream, synchronize it and compare against an independent double-precision mathematical reconstruction for odd dimensions, rank tails and typical transformer shapes. FP32 tolerances are 0.0003, FP16 0.006 and BF16 0.04 for the seeded test distributions, with matching absolute and relative tolerances.

V2 added `NQ_HIP_VARIANT=wave32` for single-token decode, with one logical 32-lane group per output and shuffle reductions. The same regression suite passed for each variant. Keep `lds` as the default given the shape-dependent results. The separate prefill kernel is unchanged by this selection. [Variant timing and numerical results](benchmarks.md)
