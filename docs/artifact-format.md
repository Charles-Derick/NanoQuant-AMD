# Versioned Qwen3 artifact format

A sealed model is a directory containing manifest.json, config/, blocks/, auxiliary.pt and, for scale-distilled runs, distilled.pt. The manifest names the official model revision when revision.txt is available. It records the source Safetensors hashes, model and calibration digests, the compression configuration, all sealed file sizes and SHA-256 digests, stage timings and allocator peaks. The manifest is written only after all blocks and optional scale distillation finish.

Each block has two LSB-first int32 factor tensors per projection, scales and optional bias. Dense state is retained for embeddings, normalization and any applicable non-factored components. A normal pretrained original Qwen3-0.6B model uses tied embeddings, and the artifact stores that tensor once. The model reload replaces every listed Linear projection before moving the complete model to its final device. Native HIP consumes the two binary factors directly.

The work/ directory contains resumable calibration statistics and teacher-logit checkpoints. It is outside the sealed file list. It is useful during compression and is not required at inference. Sealed bundle size includes the manifest, tokenizer/config, all packed and dense weights, archive overhead and separate distilled scales. The inspect command reports each of those categories.

Use the same source, corpus, settings and output directory to resume a partial compression. The journal binds those settings to block checkpoints. Published blocks can be reused after an interruption. A change in the calibration or configuration requires a separate output directory.
