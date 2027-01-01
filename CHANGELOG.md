# Changelog

This changelog covers the QuiltMesh fork (`Skippy-QM`) on the `quiltmesh`
branch. The fork starts from upstream Skippy v0.80.18 (`09b894b3`); upstream
history is in the upstream repository's tags and release notes. Entries below
are compiled from this repository's tags and commit history.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Fork release tags use the `qm-v0.80.18-N` scheme.

## Unreleased

### Changed

- Documented looped-trunk planning and Windows bundles in the fork README (#17).
- Tightened fork README wording (#18).

## qm-v0.80.18-17 - 2026-12-30

### Added

- Plan looped trunks using their stored layer ranges, keeping repeated cores on
  one worker and refusing cuts inside the core (#16).

## qm-v0.80.18-16 - 2026-12-30

### Added

- Warm split stages at startup and cache Vulkan compute pipelines on disk with
  `GGML_VK_PIPELINE_CACHE_DIR` (#15).

## qm-v0.80.18-15 - 2026-12-29

### Added

- Experimental Vulkan integer-dot receipts with on-device digests (#2, #12).
- Keep the draft model context between replies of a chat (#13).

### Fixed

- Stop serving when a chosen GPU backend finds no GPU (#14).

### Internal

- Skip inference qualification outside the upstream repository (#11).

## qm-v0.80.18-14 - 2026-12-28

### Added

- Windows x86_64 CPU and Vulkan Skippy bundles (#10).
- Reuse split prompts by label and forget them when idle (#9).

## qm-v0.80.18-13 - 2026-12-26

### Added

- Fork source CI on GitHub-hosted runners (#3).
- Vulkan lavapipe test that runs without a GPU (#1).

### Fixed

- Issue no receipts for Q2_K weights on CUDA (#6).
- Use the f32 activation scale for Q8_0 batches on CUDA (#5).
- End the process without the libraries' exit handlers on Linux (#7).
- Run `vulkaninfo` only when Vulkan can be chosen (#8).

### Internal

- Skip the license agreement on the owner's pull requests (#4).

## qm-v0.80.18-12 - 2026-12-25

### Changed

- Fill verify windows to a fixed width so timing does not reveal predictable
  text.
- Step the draft model back after a rejected guess.

### Fixed

- Keep filled verify windows at their set width.
- Send protocol messages of any size in one write.

## qm-v0.80.18-11 - 2026-12-25

### Added

- Per-window guess masks and loopback server refusal of public `Host` names.

### Changed

- Rename the project to Skippy-QM and license fork changes under
  AGPL-3.0-or-later.

## qm-v0.80.18-10 - 2026-12-24

### Changed

- Send each stage message in one write.
- Build releases on Ubuntu 22.04 for an older glibc floor.

### Fixed

- Check the downstream socket without waiting.
- Send token IDs that completed no text.

## qm-v0.80.18-9 - 2026-12-24

### Added

- Qwen4 pre-tokenizer support for stage chains.

### Fixed

- Leave an unused MTP head out of the final stage.
- Skip rollback inputs that a graph does not use.
- Distinguish a stage's token axis from the model width.

## qm-v0.80.18-8 - 2026-12-24

### Added

- `plan-split --source-sha256` lets callers supply a known model digest.

### Fixed

- Wait for a loading downstream as long as configured.

## qm-v0.80.18-7 - 2026-12-24

### Fixed

- Do not send predicted tokens back through intermediate stages.

## qm-v0.80.18-6 - 2026-12-24

### Added

- Linux x86_64 packages carry SSE4.2 and AVX2 builds of ggml's CPU library.

### Changed

- Make ONNX serving an optional `skippy-cli` feature and leave it out of
  releases.
- Build releases under any name of this repository.

## qm-v0.80.18-5 - 2026-12-23

### Added

- Keep token IDs from the stages that relay them.
- Clarify QuiltMesh fork purpose and releases in the README.

## qm-v0.80.18-4 - 2026-12-22

### Fixed

- Skip `vulkaninfo` when Vulkan is declared explicitly for hardware profiling.

## qm-v0.80.18-3 - 2026-12-22

### Changed

- Build CUDA bundles without NCCL.

## qm-v0.80.18-2 - 2026-12-22

### Changed

- Build CUDA bundles for consumer GPUs only (architecture list
  `61;75;86;89;120`).

## qm-v0.80.18-1 - 2026-12-22

### Added

- QuiltMesh release bundles for Linux x86_64 CPU, Vulkan and CUDA 12, and a
  fork README note.
- Caller-chosen split points and run IDs in `plan-split`.
- Opt-in token ID input and output for stage 0.

### Removed

- Usage analytics: the `skippy-analytics` crate, `skippy analytics` command and
  project key.
