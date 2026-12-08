# Reproduce the 0.6B workflow

From the source checkout, complete [installation](install.md), then set:

    export HSA_ENABLE_DXG_DETECTION=1 OMP_NUM_THREADS=2
    python -m nanoquant_amd.resources qwen3-0.6b-base --kd --backing .
    bash scripts/fetch-qwen-0.6b.sh

The original Qwen3-0.6B-Base source is pinned to revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. The download helper checks its published Safetensors SHA-256 and reuses existing verified weights. [Original checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/model.safetensors)

To reproduce the recorded corpus, install `requirements/eval.txt` and retrieve the train and test Parquet files from the pinned WikiText-2 tree. The preparation script validates both hashes, takes the first 300 train rows and joins each split with single newlines. [Pinned WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/f776294184f13b8ff2337b3841cf9269a6216d1e/wikitext-2-raw-v1)

    mkdir -p build/corpus
    corpus_url=https://huggingface.co/datasets/Salesforce/wikitext/resolve/f776294184f13b8ff2337b3841cf9269a6216d1e/wikitext-2-raw-v1
    curl --fail --location "$corpus_url/train-00000-of-00001.parquet" -o build/corpus/train.parquet
    curl --fail --location "$corpus_url/test-00000-of-00001.parquet" -o build/corpus/test.parquet
    python scripts/prepare-wikitext-v2.py build/corpus
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

## Compress and resume

    nanoquant-amd compress --source models/Qwen3-0.6B-Base \
      --corpus build/corpus/train.txt --backend rocm --backing . --bits 2 --preset smoke \
      --output artifacts/qwen3-2bit-smoke

Repeat with `--preset tuned` and a fresh output such as `artifacts/qwen3-2bit-tuned` for the longer reconstruction. Use `--bits 1 --preset smoke` with another fresh directory for the 1-bit run. Smoke uses four 128-token sequences, 12 ADMM outer iterations and one training epoch per refinement stage. Tuned uses the same samples with 32 iterations and two epochs. The experimental research preset is more expensive. Supply `--backing PATH` to check capacity on a separate host backing volume.

Ctrl+C requests a stop at the next safe boundary. Reissue the exact compression command to resume a partially completed run. Existing sealed artifacts reject another compression job using the same output path. Verify and inspect with:

    nanoquant-amd registry artifacts
    nanoquant-amd verify-artifact artifacts/qwen3-2bit-smoke
    nanoquant-amd inspect-artifact artifacts/qwen3-2bit-smoke

## Generate and evaluate

    nanoquant-amd generate --artifact artifacts/qwen3-2bit-smoke --backend hip \
      --context 256 --max-new 24 --prompt 'The tallest mountain on Earth is'
    python benchmarks/model_v2.py --source models/Qwen3-0.6B-Base --backend rocm \
      --corpus build/corpus/test.txt --out build/dense.json
    python benchmarks/model_v2.py --artifact artifacts/qwen3-2bit-smoke --backend hip \
      --corpus build/corpus/test.txt --trace build/hip-trace.pt --out build/packed-hip.json
    python benchmarks/model_v2.py --artifact artifacts/qwen3-2bit-smoke --backend rocm \
      --corpus build/corpus/test.txt --trace build/rocm-trace.pt --out build/packed-rocm.json
    python benchmarks/compare_v2.py build/rocm-trace.pt build/hip-trace.pt --out build/numeric.json
    python benchmarks/packed_projection.py --out build/projection.json

With the default evaluation, the same first 8,192 input tokens are evaluated in 256-token windows, scoring 8,191 next tokens. The seeded eight-probe fixture and three prompts live in the benchmark script. Compare timings only under equivalent conditions. Run the projection harness with `--cpu-only` for the CPU reference.

Run `python benchmarks/standalone_v2.py --help` for the original-weight-denied reload smoke.

## Serve on localhost

    nanoquant-amd serve --artifact artifacts/qwen3-2bit-smoke --backend hip \
      --port 8090 --context 256

In a second shell:

    curl http://127.0.0.1:8090/health
    curl -N http://127.0.0.1:8090/v1/completions \
      -H 'Content-Type: application/json' \
      -d '{"prompt":"The capital of France is","max_tokens":12,"stream":true}'

`GET /v1/models` lists the selected artifact. Post `{}` to `/models/load` or `/models/unload` to manage the resident model. To cancel a live stream, send `{"id":"..."}` containing its `X-Request-ID` header to `/cancel`. The local API implements a subset of text completions and is designed for trusted loopback clients.

    python benchmarks/serve_v2.py --artifact artifacts/qwen3-2bit-smoke --out build/local-service.json
