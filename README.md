# NanoQuant-AMD: Native HIP and ROCm Implementation of Samsung NanoQuant

NanoQuant-AMD is an independent research project that brings Samsung's NanoQuant compression workflow to AMD GPUs. It uses PyTorch on ROCm for calibration and reconstruction, preserves binary factors in a standalone artifact, and runs packed projection decode and prefill in native HIP. Samsung Electronics and AMD do not maintain or endorse this project.

The goal is to investigate the storage, memory, speed and quality trade-offs of binary factorization on readily available AMD hardware. This experimental snapshot validates the pipeline on original Qwen3-0.6B-Base weights. Compressed model quality remains the principal limitation.

## How it works

The compressor collects diagonal statistics, applies Samsung's pinned LB-ADMM factorization, refines blocks and distills scales. It checkpoints completed transformer blocks. The standalone runtime verifies the packed artifact and uses native HIP for the packed projections and Torch ROCm for attention, normalization, cache updates and other remaining operations. A portable Torch reference supports CPU and ROCm. See [mathematics](docs/mathematical-method.md), [HIP port](docs/amd-port.md) and [artifact format](docs/artifact-format.md).

## Tested environment

AMD Radeon RX 9060 XT (gfx1200), Ubuntu 24.04 under WSL2, ROCm 7.2.1, Python 3.12, ROCm PyTorch 2.9.1 and Transformers 4.51.3. The HIP build targets gfx1200. Whole-model experiments cover Qwen3-0.6B-Base only. See the [installation guide](docs/install.md) for runtime pins, kernel compilation and CPU reference tests.

## Quick start

After provisioning the ROCm Python environment and installing the project as described in [installation](docs/install.md), run from the repository root.

    export HSA_ENABLE_DXG_DETECTION=1 OMP_NUM_THREADS=2
    bash verify.sh
    python -m nanoquant_amd.resources qwen3-0.6b-base --kd --backing .
    bash scripts/fetch-qwen-0.6b.sh

Prepare a local calibration corpus following [reproduction](docs/reproduce.md), then run:

    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    nanoquant-amd compress --source models/Qwen3-0.6B-Base \
      --corpus build/corpus/train.txt --backend rocm --backing . --bits 2 --preset smoke \
      --output artifacts/qwen3-2bit-smoke
    nanoquant-amd verify-artifact artifacts/qwen3-2bit-smoke
    nanoquant-amd generate --artifact artifacts/qwen3-2bit-smoke --backend hip \
      --context 256 --max-new 24 --prompt 'The tallest mountain on Earth is'

The fetch script downloads roughly 1.19 GB of original weights and verifies the publisher's weights digest. A resumed run uses the same settings and output path. The [reproduction guide](docs/reproduce.md) provides the baseline, benchmark, resume, and HTTP service commands, including offline inference and an independent reference comparison.

## Experimental results

| Qwen3-0.6B-Base variant | Sealed size or original weights | Effective bits/parameter | Peak Torch inference VRAM | WikiText-2 perplexity ↓ | Small completion probes |
|---|---:|---:|---:|---:|---:|
| Original BF16 | 1,192.14 MB | 16.00 | 1.660 GB | 24.78 | 7/8 |
| 2-bit smoke | 410.40 MB | 5.51 | 0.861 GB | 288,429.82 | 0/8 |
| 1-bit smoke | 382.42 MB | 5.13 | 0.833 GB | 4,986.03 | 2/8 |
| 2-bit tuned | 410.41 MB | 5.51 | 0.861 GB | 310.70 | 3/8 |

The tuned configuration compressed the model in 189.16 seconds. For one warmed 160-token prompt it achieved 59.0 decode tokens/s and 1,158 prefill tokens/s versus 57.4 and 5,278 for dense ROCm. The retained dense embedding and archive contents keep effective whole-model bit rates above the nominal factor targets. The tuned model still had 12.5× baseline perplexity. See [methodology and measured data](docs/benchmarks.md).

## Limitations and roadmap

Quality varies substantially with reconstruction settings. The preview has limited hardware and model coverage. Packed prefill is slower in the measured whole-model runs. ROCprofiler hardware counters were unavailable in the tested WSL environment, and the current larger model memory estimate exceeds available WSL RAM. Upstream research equivalence and support for 4B, 8B, 14B or larger models remain unverified. Priorities are matched upstream-quality experiments, repeated runs, sharded checkpoint loading, and measurable HIP prefill improvements. See [limitations](docs/limitations.md).

## Attribution and license

Credit the original NanoQuant research to Hyochan Chong, Dongkyu Kim, Changdong Kim and Minseop Choi. This independent implementation was developed with AI assistance. See the [original paper](https://arxiv.org/html/2602.06694v2) and [pinned Samsung source](https://github.com/SamsungLabs/NanoQuant/tree/a9e0a430881ff80d83b622c3129e330dc33c04f5).

Project source is prepared under [Apache 2.0](LICENSE). Vendored optimi code retains its [MIT license](licenses/optimi-MIT.txt). See [NOTICE](NOTICE) and the [third-party attribution](THIRD_PARTY_NOTICES.md).
