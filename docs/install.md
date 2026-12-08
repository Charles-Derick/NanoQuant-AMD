# Installation

## Runtime

The verified setup used Linux x86-64, Python 3.12, Ubuntu 24.04 under WSL2, an RX 9060 XT and ROCm 7.2.1. Use AMD's WSL instructions to install a supported driver and ROCm runtime, then install device-specific PyTorch wheels into a dedicated Python environment. AMD publishes versioned instructions and compatibility details. The repository distributes source and references to dependencies. [AMD WSL installation](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2/docs/install/installrad/wsl/install-pytorch.html) · [AMD WSL support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html)

The exact verified package metadata is in [tested runtime versions](../requirements/tested-runtime.txt). That list records the tested ROCm PyTorch and Triton variants as well as the shared dependency versions. Install those vendor wheels from AMD's index for your platform and use the listed versions as constraints to reproduce the test environment. Do not use an accelerator-agnostic install to replace an existing ROCm build. The matching Torch runtime is required for GPU execution, and the CPU reference can run in a CPU PyTorch environment.

## Install the Python package and build native HIP

Activate your prepared Python environment. From the root of the checkout:

    python -m pip install -r requirements/build.txt
    python -m pip install --no-deps --no-build-isolation .
    python -m pip install --only-binary=:all: --require-hashes --no-deps \
      -r requirements/qwen-wheels.lock
    export HSA_ENABLE_DXG_DETECTION=1 OMP_NUM_THREADS=2
    python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
    bash verify.sh

The wheel lock records the optional Linux x86-64/Python 3.12 model overlay used with the tested runtime. It expects the shared dependencies already provisioned with PyTorch. Install the pinned optional Parquet tool with `python -m pip install -r requirements/eval.txt` for the evaluation workflow. Build and lock installation use standard Python package distribution channels.

The verification script builds the native library and a HIP vector test before executing the regression suite. `bash verify.sh --cpu` skips GPU checks and does not need a HIP compiler. To skip compilation for CLI work, use the ROCm or CPU reference instead of HIP. `ROCM_PATH` or `HIPCC` can override the compiler path. By default the HIP runtime looks for `build/libnanoquant_amd.so` relative to the working directory.

## Troubleshooting

- A missing gfx1200 device or unavailable HIP backend is reported as an error. Check driver support, the ROCm Torch variant, compiler location and `HSA_ENABLE_DXG_DETECTION` inside WSL2.
- A checkpoint digest error requires a known-good local artifact. Supply the sealed directory and keep its configuration and tokenizer together.
- The resource preflight checks available RAM, disk and GPU memory. Use `--backing PATH` to check a separate host backing volume on WSL. The download script accepts `NQ_BACKING` for the same purpose.
- If ROCprofiler reports missing KFD topology nodes under WSL, use the supplied synchronized HIP-event benchmark. The events do not expose hardware counters.
