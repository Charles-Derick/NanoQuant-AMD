# Research limitations

- The best compressed pilot reached 310.70 perplexity versus 24.78 for the original and scored 3/8 versus 7/8 probes. The tested artifacts can generate text, often with repetitive or poor continuations. Practical model quality and equivalence to Samsung's published experiments require further work.
- The measured whole-model bundles use 5.13 to 5.51 bits per parameter at nominal targets of one or two bits because of retained weights and archive contents.
- Native packed prefill is substantially slower than dense ROCm for the measured long prompt. Packed load includes integrity checks and CPU placeholders. Wave32 decode gains vary by shape, so LDS is the default.
- Hardware validation covers the RX 9060 XT on WSL2. ROCprofiler hardware-counter tracing failed at WSL GPU discovery. Other gfx1200 devices, Linux distributions and drivers require independent testing.
- Qwen3-0.6B-Base is the only verified whole-model architecture. The modeled 4B full compression path needs 17.27 GB available host RAM versus 6.87 GB observed. Sharded source streaming, larger-model calibration and support for 4B, 8B, 14B and mixture-of-experts remain unverified.
- Cancellation is cooperative at safe reconstruction or generation boundaries. For compression, an incomplete block is recomputed. The CPU placeholder and mmap paths have different memory trade-offs. The HTTP service is limited to local, trusted clients and one selected artifact.
- The performance rows are single-process measurements. The eight completion probes are small controls, and neither a conventional quantized-model quality baseline nor a general coding-ability claim is included.
