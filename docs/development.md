# Development

This page covers working on Skippy-QM, the QuiltMesh fork of Skippy. The fork
follows upstream Skippy v0.80.18 on the `quiltmesh` branch. Commands run from
the repository root with [Just](../Justfile); the upstream CI contract is in
[ci/README.md](../ci/README.md), and the upstream release process is in
[RELEASE.md](../RELEASE.md).

## Layout

| Path | Contents |
| --- | --- |
| `crates/` | Main Rust workspace: CLI, runtime, serving, protocol, topology, caches, model tooling, packages, receipts, API and benchmarks |
| `skippy-api-rs/` | Separate Rust facade workspace; check it independently of the main workspace |
| `skippy_api/` | C++ facade, headers and native API contracts |
| `llama_cpp/` | Pinned llama.cpp source metadata and the ordered core, model-support and generated patch queues |
| `ci/` | CI target manifests, imported Just recipes, compiler images and upstream CI documentation |
| `scripts/` | Build, packaging, native generation, qualification, reporting and benchmark automation |
| `docs/` | Operator guides, compatibility and family status, designs, specs and runbooks |
| `docs-site/` | Nextra documentation site and deployment scripts |
| `evals/` | Performance and correctness evaluation workloads |
| `tools/` | Small workspace tools such as process supervision |
| `fixtures/` | Test fixtures |
| `.github/` | Workflows, composite actions, path filters, PR template and protected CI scripts |

The main CLI entry point is `crates/skippy-cli`. Runtime execution lives in
`crates/skippy-runtime`, serving coordination in `crates/skippy-serving`, and
the shared HTTP surface in `crates/skippy-inference-api`.

## Local commands

The Rust toolchain is pinned in `rust-toolchain.toml` (Rust 1.100.1). CI
installs Just 1.59.0; Python automation uses the version in `.python-version`
(3.12), and the documentation site requires Node.js 22.23 or newer. You also
need CMake, Ninja, a native C/C++ toolchain and the platform linker/toolkit for
the backend you build. On Windows, build from Git Bash with the Visual Studio
C++ environment; see [CONTRIBUTING.md](../CONTRIBUTING.md) for Windows ARM64
notes.

| Command | What it does |
| --- | --- |
| `just build` | Build the CLI and a verified adjacent native runtime. `just build cpu` forces a portable CPU runtime; macOS defaults to Metal and Linux/Windows to CPU. |
| `just skippy-cli-build` | Build only the CLI when a compatible native runtime is already present. |
| `just test` | Run the Rust facade tests and the workspace tests offline (`--no-default-features`). |
| `just test-changed [base]` | Run tests only for crates changed since `base` (default `HEAD`). |
| `just test-rerun` | Re-run failed or incomplete tests from the latest recorded nextest run. |
| `just lint` | Prepare llama.cpp, check graph input reuse, check formatting and run Clippy with warnings denied. |
| `just format` | Format all Rust code. |
| `just deny` | Run `cargo deny check advisories` against `deny.toml`. |
| `just ci` | Run `lint`, `test` and `llama-check`. |
| `just llama-prepare` | Prepare the pinned llama.cpp tree and patch queues. |
| `just llama-check` | Check public headers, patch regeneration, Graph Contracts and generated API docs. |
| `just native-checkpoint-tests` | Run native checkpoint, sampling-history and recurrent-retention CTest entries. |
| `just ci-automation-setup DIR` / `just ci-automation` | Install the isolated reporting test dependencies and run the offline automation and controller contracts. |
| `just docs-install` / `just docs-dev` / `just docs-build` | Install, serve locally and build the `docs-site` Nextra site. |
| `just hooks-install` / `just check-commits [base]` | Install the local commit hook and validate Conventional Commits subjects (default `origin/main`). |

Default tests are offline and use isolated temporary state. Model-backed and
hardware qualification is explicit and uses immutable fixtures; missing
fixtures or devices must fail or stay pending, never pass as skips. Run Cargo
commands serially within one checkout, and keep `llama_cpp/upstream.txt` and the
ordered patch queues authoritative when changing native code.

## CI workflow map

There are 22 workflow files in `.github/workflows/`. The fork's active PR checks
run on GitHub-hosted Ubuntu runners. The upstream workflows are retained for
reference and upstream use, but most jobs are gated by
`github.repository == 'Mesh-LLM/skippy'` (or require `refs/heads/main`) and do
not execute in this fork.

All external GitHub Actions used by workflows and composite actions are pinned
to full commit SHAs. The only non-SHA `uses` references are three calls from
Depot PR dispatchers to upstream reusable workflows at
`Mesh-LLM/skippy/.github/workflows/{ci,docs}.yml@main`; those are intentionally
kept on protected `main` and are excluded from Dependabot updates in
`.github/dependabot.yml`.

### Active fork workflows

| Workflow | Trigger | Purpose |
| --- | --- | --- |
| [`quiltmesh-ci.yml`](../.github/workflows/quiltmesh-ci.yml) | Pull requests touching code/CI paths, manual dispatch | Fork source checks on GitHub-hosted Ubuntu 24.04: offline CI script/workflow automation, formatting/Clippy/FFI binding check, Rust and C++ tests, native checkpoint tests, and C++ format/clang-tidy/sanitizer checks. Source jobs build the CPU toolchain image from `ci/Dockerfile` and run recipes inside it. |
| [`quiltmesh-pr-checklist.yml`](../.github/workflows/quiltmesh-pr-checklist.yml) | Pull request opened, edited, synchronized, reopened or ready for review | Checks the Conventional Commits PR title and all acceptance criteria from the base branch's PR template; the repository owner needs no license checkbox. |
| [`quiltmesh-vulkan-lavapipe.yml`](../.github/workflows/quiltmesh-vulkan-lavapipe.yml) | Pull requests touching runtime/native/build paths, manual dispatch | Builds the Vulkan runtime and CLI, runs synthetic dense and MoE models on Mesa lavapipe and compares generated text with CPU; also checks receipt digests. No real GPU, quantized weights or split stages. |
| [`quiltmesh-release.yml`](../.github/workflows/quiltmesh-release.yml) | Tags matching `qm-v*`, manual dispatch | Builds Linux x86_64 CPU/Vulkan/CUDA 12 bundles and Windows x86_64 CPU/Vulkan bundles, verifies the Linux CPU bundle starts on Ubuntu 22.04 and Debian 12, and creates a draft GitHub release for a `qm-v*` tag. Publishing the draft is manual. |
| [`deny.yml`](../.github/workflows/deny.yml) | Pull requests touching manifests/lockfiles/`deny.toml`, pushes to `main`, daily `05:17` UTC schedule | Builds `cargo-deny` 0.22.3 and runs the advisory check. It has no repository guard, so matching fork pull requests run it and the schedule fires on the default branch if Actions are enabled. |

### Upstream workflows retained in this fork

| Workflow | Trigger | Purpose and fork status |
| --- | --- | --- |
| [`ci.yml`](../.github/workflows/ci.yml) | Pull requests, `pull_request_target`, push to `main`, schedule, manual dispatch, reusable call | Upstream main CI: path routing, automation, quality canary, Graph Contracts, 16 package/runtime targets and device smokes, and the CI gate. Upstream-gated; does not run in this fork. |
| [`ci-pr.yml`](../.github/workflows/ci-pr.yml) | Pull request paths | Depot PR dispatcher calling upstream `ci.yml@main`; upstream/Depot-gated only. |
| [`ci-images.yml`](../.github/workflows/ci-images.yml) | Pull requests, push to `main` or manual dispatch on image paths | Builds, smokes and (on protected main) publishes CPU/CUDA/ROCm compiler images. Upstream-gated for publication; fork PRs may schedule skipped jobs on image paths. |
| [`ci-image-builds.yml`](../.github/workflows/ci-image-builds.yml) | Reusable call from `ci-images.yml` | Builds and smokes compiler images and validates image targets. Helper is effectively upstream-gated. |
| [`ci-images-pr.yml`](../.github/workflows/ci-images-pr.yml) | Pull request image paths | Depot PR dispatcher calling upstream `ci.yml@main`; upstream/Depot-gated only. |
| [`docs.yml`](../.github/workflows/docs.yml) | Pull requests or push to `main` on `docs-site/**`; reusable call | Builds the Nextra site and deploys beta/production artifacts. Upstream-gated; does not run in this fork. |
| [`docs-pr.yml`](../.github/workflows/docs-pr.yml) | Pull request on `docs-site/**` | Depot PR dispatcher calling upstream `docs.yml@main`; upstream/Depot-gated only. |
| [`pr-checks.yml`](../.github/workflows/pr-checks.yml) | `pull_request_target` events, workflow run/check/status events | Protected upstream `PR checks` aggregate and commit-title check. The aggregate is upstream-gated; the `Commit convention` job has no repository guard and should be checked against fork Actions settings. |
| [`fork-native.yml`](../.github/workflows/fork-native.yml) | `workflow_run` after upstream CI | Approved-fork controller that re-runs selected upstream CI and inference on the fork candidate. Upstream-gated only. |
| [`inference.yml`](../.github/workflows/inference.yml) | `pull_request_target`, daily `14:00` UTC schedule, manual dispatch, reusable call | Upstream qualification route/plan/native ladder and nightly publication. Upstream-gated only. |
| [`inference-retry.yml`](../.github/workflows/inference-retry.yml) | `workflow_run` after Inference qualification or Release | Retries infrastructure-only qualification failures up to three attempts. Upstream-gated only. |
| [`inference-performance.yml`](../.github/workflows/inference-performance.yml) | Manual dispatch and reusable call | Measures protected commits on one host/backend and publishes evidence artifacts. Upstream-gated only; needs the upstream inference lab secret. |
| [`inference-performance-pr.yml`](../.github/workflows/inference-performance-pr.yml) | Issue comment created (`/perf`) | Admits and reports controlled A/B performance runs on pull requests. Upstream-gated only. |
| [`inference-performance-nightly.yml`](../.github/workflows/inference-performance-nightly.yml) | Daily `11:07` UTC schedule, manual dispatch | Plans nightly performance lanes against the last successful night, checks regression evidence, records MLflow and publishes the Hugging Face card. Upstream-gated only. |
| [`llama-upgrade.yml`](../.github/workflows/llama-upgrade.yml) | Daily `20:17` Australia/Sydney schedule, manual dispatch | Resolves and freezes an upstream llama.cpp upgrade candidate, runs full CI and bounded repairs, and publishes the upgrade pull request. Upstream ref-gated (`main`) only. |
| [`llama-upgrade-repair.yml`](../.github/workflows/llama-upgrade-repair.yml) | Reusable call from `llama-upgrade.yml` | Runs the bounded repair agent against a failed upgrade candidate; ref-gated to `main`. |
| [`release.yml`](../.github/workflows/release.yml) | Daily `17:00` UTC schedule, manual dispatch | Upstream release: stages the version commit, reuses CI/docs/inference validation, verifies and publishes the private release ledger, regroups release notes, publishes crates and deploys docs. Upstream-gated only. |

### Coverage and consolidation gaps

- There is no single fork aggregate status or artifact-coverage workflow.
  `quiltmesh-ci.yml` exposes separate `automation` and `source` jobs, alongside
  `quiltmesh-pr-checklist.yml`, `quiltmesh-vulkan-lavapipe.yml` and `deny.yml`.
  Branch protection must select the intended fork checks explicitly. A future
  small aggregate/coverage workflow could read check/status and artifact
  results without rebuilding; none was added here to avoid competing with
  existing upstream `PR checks` and fork branch protection.
- Fork PR CI does not cover real GPU execution, quantized models, split stages
  or Windows builds. Those paths are covered only by the upstream-only
  workflows or by the manual/tag-triggered fork release workflow.
- `quiltmesh-release.yml` builds and starts only the Linux x86_64 CPU bundle
  under Ubuntu 22.04 and Debian 12. It does not run GPU inference or start the
  Windows, Vulkan or CUDA bundles in a GPU environment, and it does not sign or
  notarize artifacts.
- Upstream workflows remain in the tree and several have triggers that can
  exist on the fork even when their jobs skip. Review fork repository Actions
  settings and required checks; in particular, `deny.yml` (no repository gate)
  and `pr-checks.yml` `Commit convention` (no repository gate) are worth
  checking after repository settings changes.
- Recommended future consolidation: keep the fork's five workflows focused and
  small; for upstream, only collapse the Depot PR dispatcher wrappers or shared
  inference-performance entrypoints when their protected-runner constraints
  allow it. Avoid merging the large package matrix into the fork path unless
  GPU runners and publication secrets are intentionally added.

## Release process

### Fork releases (`quiltmesh`)

Fork release tags use `qm-v0.80.18-N`. Pushing such a tag or dispatching
[`quiltmesh-release.yml`](../.github/workflows/quiltmesh-release.yml) builds:

- Linux x86_64 CPU, Vulkan and CUDA 12 bundles in `ubuntu:22.04` or the pinned
  `nvidia/cuda:12.9.2-devel-ubuntu22.04` container. The CUDA architecture list
  is `61;75;86;89;120` for consumer GPUs and NCCL is removed.
- Windows x86_64 CPU and Vulkan bundles on `windows-2022`, including the
  runtime `doctor` check.

Each bundle archive contains the CLI, licenses and `native-runtimes/`; a
`.sha256` sidecar is written beside it. The Linux CPU bundle is unpacked and
started on Ubuntu 22.04 and Debian 12 by the `start` job. A `qm-v*` tag creates a draft GitHub release;
publishing it is a manual step. QuiltMesh pins the resulting bundles by
SHA-256. Linux bundles require glibc 2.35 (enforced during the build) and
`libgomp1`.

### Upstream releases (`Mesh-LLM/skippy`)

[RELEASE.md](../RELEASE.md) documents the upstream release workflow, which is
not used by this fork's draft-release flow. Upstream `release.yml` runs daily
or on dispatch, stages the version commit, calls the shared CI, docs and
inference workflows, and requires the full 13-bundle roster across macOS arm64,
Linux x86_64, Linux arm64 and Windows x86_64. Upstream releases also handle
release-note regrouping (Keep a Changelog sections), crates.io publication and
production documentation deployment. No Apple Developer ID/notarization or
Windows Authenticode signing is configured.

## Cross-platform and conformance status

- **Backends:** Skippy supports CPU, Metal, CUDA, ROCm and Vulkan. The fork's
  release workflow produces Linux x86_64 CPU/Vulkan/CUDA 12 and Windows x86_64
  CPU/Vulkan bundles only; macOS and ROCm builds remain upstream's.
- **Fork CI coverage:** Hosted Ubuntu 24.04 only. `quiltmesh-ci.yml` covers
  offline automation, Rust/C++ source checks, native checkpoint tests and
  C++ format/tidy/sanitizers. `quiltmesh-vulkan-lavapipe.yml` covers CPU
  Vulkan via Mesa lavapipe with synthetic dense and MoE models and receipt
  digest checks; it explicitly excludes real GPU behavior, quantized weights
  and split stages.
- **Model families:** See [FAMILY_STATUS.md](FAMILY_STATUS.md) for the support
  matrix, topology constraints and exceptions, [FAMILY_QUALIFICATION.md](FAMILY_QUALIFICATION.md)
  for the measurement process, [COMPATIBILITY.md](COMPATIBILITY.md) for GGUF
  and retained identifiers, and [NATIVE_PARITY.md](NATIVE_PARITY.md) for the
  native parity frontdoor. These upstream qualification records are not rerun
  by fork pull-request CI.
- **Receipts:** Inference receipts are experimental and off by default. See
  [RECEIPTS.md](RECEIPTS.md) for supported backends/quantizations and open
  limitations. The Vulkan integer-dot profile enabled by
  `SKIPPY_EXPERIMENTAL_VULKAN_RECEIPTS=1` was tried on two NVIDIA cards and is
  not qualified.
- **ONNX:** ONNX serving is an optional `onnx` feature of `skippy-cli`;
  release builds omit it because ONNX Runtime requires AVX at process start.
- **Windows/Linux requirements:** Windows users need the Microsoft Visual C++
  Redistributable (and a compatible NVIDIA driver for CUDA). Linux bundles
  need glibc 2.35+ and `libgomp1`. Windows ARM64 CPU is an upstream package
  target and is not part of the fork release roster.
