# Skippy-QM

[![CodeQL](https://github.com/kdsmith18542/Skippy-QM/actions/workflows/github-code-scanning/codeql/badge.svg?branch=quiltmesh)](https://github.com/kdsmith18542/Skippy-QM/actions/workflows/github-code-scanning/codeql)
[![Release](https://img.shields.io/github/v/release/kdsmith18542/Skippy-QM)](https://github.com/kdsmith18542/Skippy-QM/releases)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](LICENSING.md)

> **QuiltMesh fork.** This branch is the pinned Skippy build used by
> [QuiltMesh](https://github.com/kdsmith18542/quiltmesh) for donor stage
> chains. It follows [Mesh-LLM/skippy](https://github.com/Mesh-LLM/skippy)
> v0.80.18. The fork is licensed under AGPL-3.0-or-later, and upstream's code
> stays under its own terms ([LICENSING.md](LICENSING.md)). Fork-specific
> changes and issues belong in QuiltMesh; the guides below are upstream's and
> apply except where noted.

Skippy is an AI inference engine for local and distributed workloads. It is the inference engine that powers Mesh LLM.

Built on llama.cpp, Skippy adds production-focused model and runtime management, OpenAI- and Anthropic-compatible APIs, explicit pipeline parallelism, multi-tier KV caching, memory-aware scheduling, and hardware-specific optimizations.

Skippy supports CPU inference and GPU acceleration through Metal, CUDA, ROCm, and Vulkan. Run it on a single machine or divide one verified model across an ordered set of workers. A single CLI and configuration model takes you from local inference to multi-machine serving.

## About this fork

Fork work is on the `quiltmesh` branch. Releases are tagged `qm-v0.80.18-N`
and pinned by SHA-256 in QuiltMesh. This fork differs from upstream in these
ways:

- Usage analytics is removed: the `skippy-analytics` crate and the
  `skippy analytics` command. Skippy's own telemetry stays off unless an
  operator configures a file or an OTLP endpoint.
- `serve` adds opt-in token ID input and output for stage 0.
- `plan-split` accepts `--split-at` and `--run-id`, so the caller chooses the
  stored GGUF layer ranges. Looped trunks such as Inkling 2 Mini stay on one
  worker with their repeated core; cuts inside the core are refused.
- `plan-split --source-sha256` takes the digest of a model the caller has
  already checked, so planning does not read the whole file.
- Split stages pre-warm at startup, and Vulkan compute pipelines can be cached
  on disk with `GGML_VK_PIPELINE_CACHE_DIR`.
- Only stage 0 and the final stage handle token IDs: the stages between them
  get zeros and masked guesses, and predicted tokens never return through them.
- The first stage waits for a loading downstream as long as
  `--downstream-connect-timeout-secs` says.
- Qwen4 runs as a stage chain: its pre-tokenizer, parallel residual streams and
  rollback inputs are handled.
- A final stage that does not draft with the model's MTP head leaves the head
  out of memory.
- `--verify-fill` makes every speculative pass check the same number of tokens,
  so the time a pass takes does not show how predictable the text is.
- Each verify window has its own guess mask, and a server on a loopback address
  refuses requests that name a public host.
- Hardware profiling skips `vulkaninfo` when Vulkan is declared explicitly, so
  stage workers do not require the Vulkan CLI tools.
- Linux x86_64 packages hold two builds of ggml's CPU library, for SSE4.2 and
  for AVX2, and load the one the processor supports.
- An HTTP server on a loopback address refuses requests whose `Host` is a public
  name, so a web page cannot reach it through its own domain. A reverse proxy
  must set `Host` to `localhost` or an IP address.
- `SKIPPY_EXPERIMENTAL_VULKAN_RECEIPTS=1` turns on experimental receipts for
  Vulkan stages. They were tried on two NVIDIA cards and are not qualified. llama.cpp's integer-dot kernels
  also run on Vulkan devices with a subgroup size under 8.
- ONNX serving is an optional `onnx` feature of `skippy-cli`. Releases leave it
  out, because ONNX Runtime needs AVX as soon as the program starts.

Releases are Linux x86_64 builds for CPU, Vulkan and CUDA 12 (GTX 10 through
RTX 50, without NCCL) and Windows x86_64 CPU and Vulkan bundles, produced by
[`quiltmesh-release.yml`](.github/workflows/quiltmesh-release.yml). Linux
builds require glibc 2.35 (Ubuntu 22.04, Debian 12) and `libgomp1`. macOS and
ROCm builds remain upstream's.

## Build and run

Run repository commands from the workspace root:

```bash
just build
./target/debug/skippy --help
```

`just build` produces the CLI and a verified adjacent native runtime. A typical local invocation is:

```bash
./target/debug/skippy serve --model /path/to/model.gguf
```

See the [CLI guide](crates/skippy-cli/README.md) for runtime management, model
downloads, single-model serving, and explicit split-worker commands. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.

## Source layout

| Path | Ownership |
|---|---|
| [`crates/`](crates/) | CLI, model tooling, runtime, serving, protocol, topology, caching, metrics, and benchmarks |
| [`docs/`](docs/) | Operator guides, compatibility status, designs, experiments, and runbooks |
| [`evals/`](evals/) | Skippy performance and correctness evaluation workloads |
| [`scripts/`](scripts/) | Skippy-owned build, packaging, certification, and benchmark automation |
| [`llama_cpp/`](llama_cpp/) | Pinned llama.cpp source metadata and the durable Skippy ABI patch queue |

The main entry point is [`crates/skippy-cli`](crates/skippy-cli/). Runtime
execution lives in [`crates/skippy-runtime`](crates/skippy-runtime/), serving
coordination in [`crates/skippy-serving`](crates/skippy-serving/), and the
shared HTTP surface in
[`crates/skippy-inference-api`](crates/skippy-inference-api/).

## Key guides

- [Architecture and API boundaries](docs/ARCHITECTURE.md)
- [Retained compatibility identifiers](docs/COMPATIBILITY.md)
- [Configuration reference](docs/CONFIGURATION.md)
- [Serving settings](docs/SERVING_SETTINGS.md)
- [Continuous integration](ci/README.md)
- [Private releases](RELEASE.md)
- [Split serving](docs/SKIPPY_SPLITS.md)
- [Layer package repositories](docs/LAYER_PACKAGE_REPOS.md)
- [Qwen3-MoE native MTP](docs/QWEN3_MOE_NATIVE_MTP.md)
- [Supported model families](docs/FAMILY_STATUS.md)
- [Data flow](docs/DATA_FLOW.md)

The repository was extracted with filtered Git history from the original
workspace. Its native ABI and selected compatibility field names remain stable
where changing them would invalidate existing packages or clients.
