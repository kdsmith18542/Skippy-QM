# Licensing

This fork as a whole is licensed under the GNU Affero General Public License,
version 3 or any later version (`AGPL-3.0-or-later`), the same license as
[QuiltMesh](https://github.com/kdsmith18542/quiltmesh). The text is in
[`LICENSE`](LICENSE).

## Parts under other terms

- **Upstream Skippy.** Code from [Mesh-LLM/skippy](https://github.com/Mesh-LLM/skippy)
  stays under its authors' terms, `MIT OR Apache-2.0`. The Apache text is in
  [`LICENSE-APACHE`](LICENSE-APACHE). This fork does not change those terms:
  unmodified upstream code can still be used under them.
- **llama.cpp.** Patches in `llama_cpp/patches` are under llama.cpp's MIT
  license, including the ones added here.
- **Crates and files that name their own license** keep it.

## What the AGPL covers

It covers this fork's own changes made after the tag `qm-v0.80.18-10`. That tag
and everything before it were published under the upstream terms and stay
available under them.

This fork branched from upstream at `09b894b3`. To list the upstream files it
has changed:

```bash
git diff --name-only --diff-filter=M 09b894b3 HEAD
```

A change that is also offered to upstream is available under
`MIT OR Apache-2.0` in the form it was offered there.

## Additional permission

As an additional permission under section 7 of the AGPL, the copyright holders
of this fork's changes allow you to link or combine them with the NVIDIA CUDA
and AMD ROCm runtime libraries, and to convey the result. The AGPL's terms
continue to apply to everything except those libraries.

## Contributions

By contributing to this fork you agree to license your contribution under
`AGPL-3.0-or-later` with the additional permission above. Changes to
`llama_cpp/patches` are contributed under the MIT license.
