//! Which rounding profiles a backend may use for a weight type: the table
//! an audit picks its profiles from ([`crate::audit`]), and the one a
//! stage reads at start to know whether an audit can cover the model it
//! serves. A pair without an entry cannot be checked.

use anyhow::{Context, Result};

use crate::activation_rounding::Profile;

/// The backends with measured rounding profiles.
///
/// Vulkan counts only with [`EXPERIMENTAL_VULKAN_ENV`] set, on the node and
/// on the auditor. Its profiles model the integer-dot shaders and were
/// measured on a software driver and two NVIDIA cards
/// (RECEIPTS_MEASUREMENTS.md, "Vulkan integer-dot profile"). Without them, an
/// honest node with Q4_K_M weights on an integrated GPU passed 2 of 16
/// audits, and Q8_0 weights there passed with 1% of margin ("Vulkan on the
/// final build"). A stage on a backend
/// without a family issues no receipts, and a receipt that names one is not
/// audited (`coverage`).
///
/// ROCm compiles llama.cpp's `ggml-cuda` kernels with HIP: MMVQ
/// (`Q8DivHalf`) for decode, MMQ (`Q8Mul*`) for prefill (with MMA `Q8_0`
/// using an f32 scale `Q8MulF32`), and a hipBLAS fallback that receipts
/// force to f32 accumulation (`Raw`) via `skippy_receipt_needs_f32_matmuls`
/// because RDNA3/3.5 hipBLAS otherwise accumulates `Q6_K` at `batch > 256`
/// in f16. `Q2_K` is excluded on ROCm: its MMA kernel uses f16 block sums
/// that no profile models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendFamily {
    Cpu,
    Cuda,
    Rocm,
    Metal,
    Vulkan,
}

/// The variable that, set to `1`, turns on the experimental Vulkan profiles.
pub const EXPERIMENTAL_VULKAN_ENV: &str = "SKIPPY_EXPERIMENTAL_VULKAN_RECEIPTS";

impl BackendFamily {
    /// The family of a receipt's backend name, such as `CPU`, `CUDA0`,
    /// `ROCm0`, or `MTL0`.
    pub fn of(backend: &str) -> Option<Self> {
        let vulkan = std::env::var_os(EXPERIMENTAL_VULKAN_ENV).is_some_and(|v| v == "1");
        Self::named(backend, vulkan)
    }

    /// [`Self::of`], with Vulkan named only when `vulkan` is set.
    fn named(backend: &str, vulkan: bool) -> Option<Self> {
        if backend.eq_ignore_ascii_case("cpu") {
            Some(Self::Cpu)
        } else if backend.starts_with("CUDA") {
            Some(Self::Cuda)
        } else if backend.starts_with("ROCm") {
            Some(Self::Rocm)
        } else if backend.starts_with("MTL") || backend.eq_ignore_ascii_case("metal") {
            Some(Self::Metal)
        } else if vulkan && backend.starts_with("Vulkan") {
            Some(Self::Vulkan)
        } else {
            None
        }
    }

    /// [`Self::of`], failing for a backend without rounding profiles.
    pub fn checked(backend: &str) -> Result<Self> {
        Self::of(backend).with_context(|| format!("no rounding profiles for backend {backend} yet"))
    }
}

/// The profiles a backend may use for a weight type. A pair without an
/// entry cannot be checked, which makes the audit unusable rather than
/// letting the most lenient profile decide.
///
/// The CPU multiplies f16 weights with the f32 activation as it is
/// (`vec_dot_type` of f16 is f32, in `ggml_vec_dot_f16_f32` and the
/// llamafile kernels), and rounds the activation to bf16 for bf16 weights.
///
/// CUDA picks its kernel by batch size: MMVQ (`Q8DivHalf`) for decode,
/// MMQ (`Q8Mul*`) for prefill, and a dequantize-and-cuBLAS path that rounds
/// the activation to f16. MMQ stores the activation's scale as f16 for the
/// types that also need its block sums, and as f32 for the others, such as
/// `Q8_0` (`mmq_get_q8_1_ds_layout`).
///
/// f16 and bf16 weights on CUDA have none. For f16, decode sums the
/// products in half precision (`mmvf.cu`) and prefill runs cuBLAS with a
/// 16-bit compute type, which no profile of the activation models: an
/// honest node failed every audit, with 278 of 1,120 columns past
/// [`crate::audit`]'s tolerance. bf16 was never measured on CUDA.
///
/// Q2_K on CUDA has none either: MMQ stores the activation's scale per 64
/// values and its sums per 16 as f16, which no profile models. Honest nodes
/// had columns past the tolerance.
///
/// Metal picks its kernel by batch size and GPU generation: `mul_mv` /
/// `mul_mv_ext` (`Raw`) for decode and small batches, `mul_mv_mma` (`Raw`,
/// or `MetalMmaRaw` for `Q4_0`/`Q4_1` whose `dequantize_*` computes
/// `xb->d / 16.h` in half precision) for 2..16-row batches, `mul_mm` /
/// `mul_mm_id*` (`MetalF16`, or `F16`/`Bf16` for 16-bit float weights) on
/// simdgroup matrix units and MoE prefill, and `mul_mm_tensor`
/// (`MetalTf32Rtz`, or `Tf32Rtz` for `F16`/`BF16` weights) on Apple
/// Silicon's Metal 4 tensor ops, which truncate `f32` activations to TF32
/// round-toward-zero against threadgroup `half` (or `bfloat`) weight tiles.
///
/// Q4_1 and Q5_1 have none on CPU or CUDA: their kernels round the product
/// of the weight and activation scales, and the activation block sum, which
/// a profile of the activation alone cannot reproduce
/// (RECEIPTS_MEASUREMENTS.md, "Detection"). Metal dequantizes them without
/// quantizing the activation, so Metal covers them too.
///
/// Vulkan picks its kernel by device and batch size: the f32 shaders
/// (`Raw`), f16 weights and activations on cooperative matrices (which
/// `MetalF16` models), or integer dot products on activations that
/// `quantize_q8_1.comp` rounds (`CpuQ8`). For the weights with a minimum,
/// the integer-dot shaders are `mul_mmq.comp` for prefill (`VulkanQ8Sums`)
/// and `mul_mat_vecq.comp` for decode (`VulkanQ8SumsVector`). `mul_mmq.comp`
/// also rounds the scales of Q6_K weights (`VulkanQ8F16Scale`). Only the types
/// of Q8_0, Q4_K_M and Q5_K_M files have an entry, because no other type was
/// measured.
pub fn profiles_for(family: BackendFamily, weight_type: u32) -> Option<&'static [Profile]> {
    use crate::ggml_types::{
        GGML_BF16, GGML_F16, GGML_F32, GGML_IQ4_NL, GGML_IQ4_XS, GGML_Q2_K, GGML_Q3_K, GGML_Q4_0,
        GGML_Q4_1, GGML_Q4_K, GGML_Q5_0, GGML_Q5_1, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    };
    use Profile::{
        Bf16, CpuQ8, CpuQ8K, F16, MetalF16, MetalF16Raw, MetalMmaRaw, MetalTf32Rtz, Q8DivHalf,
        Q8MulF32, Q8MulHalf, Q8MulHalfSums, Q8MulHalfSumsDp4a, Raw, Tf32Rtz, VulkanQ8F16Scale,
        VulkanQ8Sums, VulkanQ8SumsVector,
    };
    let profiles: &'static [Profile] = match (family, weight_type) {
        (
            BackendFamily::Cpu | BackendFamily::Cuda | BackendFamily::Rocm | BackendFamily::Vulkan,
            GGML_F32,
        )
        | (BackendFamily::Cpu, GGML_F16) => &[Raw],
        (BackendFamily::Cpu, GGML_BF16) => &[Bf16],
        (BackendFamily::Cpu, GGML_Q8_0 | GGML_Q4_0 | GGML_Q5_0 | GGML_IQ4_NL) => &[CpuQ8],
        (
            BackendFamily::Cpu,
            GGML_Q2_K | GGML_Q3_K | GGML_Q4_K | GGML_Q5_K | GGML_Q6_K | GGML_IQ4_XS,
        ) => &[CpuQ8K],
        (BackendFamily::Cuda, GGML_Q4_0) => &[Q8DivHalf, Q8MulHalf, F16],
        (BackendFamily::Cuda, GGML_Q4_K | GGML_Q5_K) => {
            &[Q8DivHalf, Q8MulHalfSums, Q8MulHalfSumsDp4a, F16]
        }
        (
            BackendFamily::Cuda,
            GGML_Q8_0 | GGML_Q5_0 | GGML_Q3_K | GGML_Q6_K | GGML_IQ4_NL | GGML_IQ4_XS,
        ) => &[Q8DivHalf, Q8MulF32, F16],
        (BackendFamily::Rocm, GGML_Q8_0) => &[Q8DivHalf, Q8MulHalf, Q8MulF32, Raw],
        (BackendFamily::Rocm, GGML_Q4_0) => &[Q8DivHalf, Q8MulHalf, Raw],
        (BackendFamily::Rocm, GGML_Q4_K | GGML_Q5_K) => {
            &[Q8DivHalf, Q8MulHalfSums, Q8MulHalfSumsDp4a, Raw]
        }
        (BackendFamily::Rocm, GGML_Q5_0 | GGML_Q3_K | GGML_Q6_K | GGML_IQ4_NL | GGML_IQ4_XS) => {
            &[Q8DivHalf, Q8MulF32, Raw]
        }
        (BackendFamily::Metal, GGML_F16) => &[Raw, Tf32Rtz, F16],
        (BackendFamily::Metal, GGML_BF16) => &[Raw, Tf32Rtz, Bf16],
        (
            BackendFamily::Metal,
            GGML_F32 | GGML_Q8_0 | GGML_Q5_0 | GGML_Q5_1 | GGML_Q2_K | GGML_Q3_K | GGML_Q4_K
            | GGML_Q5_K | GGML_Q6_K | GGML_IQ4_NL | GGML_IQ4_XS,
        ) => &[Raw, MetalTf32Rtz, MetalF16, MetalF16Raw],
        (BackendFamily::Metal, GGML_Q4_0 | GGML_Q4_1) => {
            &[Raw, MetalMmaRaw, MetalTf32Rtz, MetalF16, MetalF16Raw]
        }
        (BackendFamily::Vulkan, GGML_Q8_0) => &[Raw, MetalF16, CpuQ8],
        (BackendFamily::Vulkan, GGML_Q6_K) => &[Raw, MetalF16, CpuQ8, VulkanQ8F16Scale],
        (BackendFamily::Vulkan, GGML_Q4_K | GGML_Q5_K) => {
            &[Raw, MetalF16, CpuQ8, VulkanQ8Sums, VulkanQ8SumsVector]
        }
        _ => return None,
    };
    Some(profiles)
}

/// The profiles an output head check (`head::key`, `head::every_row`) may
/// use for `weight_type` on `family`.
///
/// Head checks compare opened logits against linear products `W · x` using
/// the exact reference dequantization of `W`, so they cannot model kernels
/// that transform `W` on small batches: CUDA `block_sums` MMQ (`Q4_K`,
/// `Q5_K`), the same weights on Vulkan, and Metal `mul_mv_mma_gen` (`Q4_0`, `Q4_1`, which divide `xb->d`
/// by `16.h` in half precision for batches of 2..16 or 3..16).
///
/// llama.cpp leaves the output matrix on the CPU when the logits of 512
/// tokens do not fit the Vulkan driver's buffer limit, with every layer on
/// the device and `Vulkan` as the stage's backend. So a Vulkan head may have
/// the CPU's rounding too: `CpuQ8` for Q8_0, `CpuQ8K` for Q6_K.
pub fn head_profiles_for(family: BackendFamily, weight_type: u32) -> Option<&'static [Profile]> {
    use crate::ggml_types::{GGML_BF16, GGML_F16, GGML_Q4_0, GGML_Q4_1, GGML_Q6_K};
    use Profile::{Bf16, CpuQ8, CpuQ8K, F16, Raw, Tf32Rtz};
    let profiles = profiles_for(family, weight_type)?;
    if profiles.iter().any(|p| p.block_sums().is_some()) {
        return None;
    }
    match (family, weight_type) {
        (BackendFamily::Metal, GGML_Q4_0 | GGML_Q4_1) => None,
        (BackendFamily::Metal, GGML_F16) => Some(&[Raw, Tf32Rtz, F16]),
        (BackendFamily::Metal, GGML_BF16) => Some(&[Raw, Tf32Rtz, Bf16]),
        (BackendFamily::Metal, _) => Some(&[Raw]),
        (BackendFamily::Vulkan, GGML_Q6_K) => Some(&[Raw, F16, CpuQ8, CpuQ8K]),
        (BackendFamily::Vulkan, _) => Some(&[Raw, F16, CpuQ8]),
        _ => Some(profiles),
    }
}

/// Why no audit can check a stage on `family` that multiplies `tensors`
/// (name and GGML type), if one of them has a type without profiles.
pub fn unprofiled<'a>(
    family: BackendFamily,
    tensors: impl IntoIterator<Item = (&'a str, u32)>,
) -> Option<String> {
    let (name, ggml_type) = tensors
        .into_iter()
        .find(|(_, ggml_type)| profiles_for(family, *ggml_type).is_none())?;
    Some(format!(
        "no rounding profile for {} weights ({name}) on {family:?}",
        crate::ggml_types::type_name(ggml_type)
    ))
}

/// Why no audit can check the output head `(name, ggml_type)` on `family`.
pub fn unprofiled_head(family: BackendFamily, name: &str, ggml_type: u32) -> Option<String> {
    if profiles_for(family, ggml_type).is_none() {
        return Some(format!(
            "no rounding profile for {} weights ({name}) on {family:?}",
            crate::ggml_types::type_name(ggml_type)
        ));
    }
    if head_profiles_for(family, ggml_type).is_none() {
        return Some(format!(
            "no head rounding profile for {} output weights ({name}) on {family:?}",
            crate::ggml_types::type_name(ggml_type)
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_types::{
        GGML_BF16, GGML_F16, GGML_F32, GGML_IQ4_NL, GGML_IQ4_XS, GGML_Q2_K, GGML_Q3_K, GGML_Q4_0,
        GGML_Q4_1, GGML_Q4_K, GGML_Q5_0, GGML_Q5_1, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    };

    #[test]
    fn each_backend_names_its_own_profiles() {
        assert_eq!(BackendFamily::of("CPU"), Some(BackendFamily::Cpu));
        assert_eq!(BackendFamily::of("CUDA0"), Some(BackendFamily::Cuda));
        assert_eq!(BackendFamily::of("ROCm0"), Some(BackendFamily::Rocm));
        // a backend without qualified profiles has no family: Vulkan's are
        // experimental
        for unprofiled in ["Vulkan0", "Vulkan1", ""] {
            assert_eq!(BackendFamily::of(unprofiled), None, "{unprofiled}");
            assert!(BackendFamily::checked(unprofiled).is_err());
        }
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_Q8_0),
            Some(&[Profile::CpuQ8][..])
        );
        // CUDA's q8 kernels, never the CPU one
        let cuda = profiles_for(BackendFamily::Cuda, GGML_Q8_0).unwrap();
        assert!(!cuda.contains(&Profile::CpuQ8) && !cuda.contains(&Profile::Raw));
        // ROCm's q8 kernels include Q8MulF32 for MMA MMQ and Raw for f32 hipBLAS fallback
        let rocm = profiles_for(BackendFamily::Rocm, GGML_Q8_0).unwrap();
        assert!(
            rocm.contains(&Profile::Q8DivHalf)
                && rocm.contains(&Profile::Q8MulF32)
                && rocm.contains(&Profile::Raw)
                && !rocm.contains(&Profile::CpuQ8)
        );
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_F32),
            Some(&[Profile::Raw][..])
        );
        assert_eq!(
            profiles_for(BackendFamily::Rocm, GGML_F32),
            Some(&[Profile::Raw][..])
        );
        // the CPU kernels take the f32 activation of f16 weights as it is
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_F16),
            Some(&[Profile::Raw][..])
        );
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_BF16),
            Some(&[Profile::Bf16][..])
        );
        // the CPU quantizes K-quant activations per 256
        assert_eq!(
            profiles_for(BackendFamily::Cpu, GGML_Q4_K),
            Some(&[Profile::CpuQ8K][..])
        );
        // Q2_K batches use f16 block sums that no profile models
        assert_eq!(profiles_for(BackendFamily::Cuda, GGML_Q2_K), None);
        assert_eq!(profiles_for(BackendFamily::Rocm, GGML_Q2_K), None);
        // types without a reference dequantization or a known profile have none
        assert_eq!(profiles_for(BackendFamily::Cpu, 19), None);
        assert_eq!(profiles_for(BackendFamily::Cuda, GGML_Q4_1), None);
        assert_eq!(profiles_for(BackendFamily::Rocm, GGML_Q4_1), None);
    }

    #[test]
    fn cuda_batches_keep_the_scale_of_a_q8_0_activation_in_f32() {
        let cuda = profiles_for(BackendFamily::Cuda, GGML_Q8_0).unwrap();
        assert!(cuda.contains(&Profile::Q8MulF32) && !cuda.contains(&Profile::Q8MulHalf));
    }

    #[test]
    fn metal_profiles_cover_quantized_and_float_weights() {
        assert_eq!(BackendFamily::of("MTL0"), Some(BackendFamily::Metal));
        assert_eq!(BackendFamily::of("Metal"), Some(BackendFamily::Metal));
        let metal_q4k = profiles_for(BackendFamily::Metal, GGML_Q4_K).unwrap();
        assert!(metal_q4k.contains(&Profile::Raw));
        assert!(metal_q4k.contains(&Profile::MetalTf32Rtz));
        assert!(metal_q4k.contains(&Profile::MetalF16));
        assert!(metal_q4k.contains(&Profile::MetalF16Raw));
        assert!(!metal_q4k.contains(&Profile::MetalMmaRaw));
        for q4 in [GGML_Q4_0, GGML_Q4_1] {
            assert!(
                profiles_for(BackendFamily::Metal, q4)
                    .unwrap()
                    .contains(&Profile::MetalMmaRaw)
            );
        }
        assert_eq!(
            profiles_for(BackendFamily::Metal, GGML_F16),
            Some(&[Profile::Raw, Profile::Tf32Rtz, Profile::F16][..])
        );
        assert_eq!(
            profiles_for(BackendFamily::Metal, GGML_BF16),
            Some(&[Profile::Raw, Profile::Tf32Rtz, Profile::Bf16][..])
        );
        assert_eq!(head_profiles_for(BackendFamily::Metal, GGML_Q4_0), None);
        assert_eq!(head_profiles_for(BackendFamily::Metal, GGML_Q4_1), None);
        assert_eq!(
            head_profiles_for(BackendFamily::Metal, GGML_Q4_K),
            Some(&[Profile::Raw][..])
        );
        assert_eq!(
            head_profiles_for(BackendFamily::Metal, GGML_Q8_0),
            Some(&[Profile::Raw][..])
        );
    }

    #[test]
    fn vulkan_has_a_family_only_when_asked_for() {
        assert_eq!(BackendFamily::named("Vulkan0", false), None);
        assert_eq!(
            BackendFamily::named("Vulkan0", true),
            Some(BackendFamily::Vulkan)
        );
        for backend in ["CPU", "CUDA0", "ROCm0", "MTL0", "", "CPU+Vulkan0"] {
            assert_eq!(
                BackendFamily::named(backend, true),
                BackendFamily::named(backend, false),
                "{backend}"
            );
        }
    }

    #[test]
    fn vulkan_profiles_cover_the_measured_weight_types() {
        for t in [GGML_Q4_K, GGML_Q5_K] {
            let profiles = profiles_for(BackendFamily::Vulkan, t).unwrap();
            assert!(profiles.contains(&Profile::VulkanQ8Sums));
            assert!(profiles.contains(&Profile::VulkanQ8SumsVector));
            assert!(unprofiled_head(BackendFamily::Vulkan, "output.weight", t).is_some());
        }
        for t in [GGML_Q8_0, GGML_Q6_K] {
            let profiles = profiles_for(BackendFamily::Vulkan, t).unwrap();
            assert!(profiles.contains(&Profile::CpuQ8));
            assert!(!profiles.contains(&Profile::VulkanQ8Sums));
            assert_eq!(
                profiles.contains(&Profile::VulkanQ8F16Scale),
                t == GGML_Q6_K
            );
            // a layer on the CPU is a partial offload, which gets no receipts
            assert!(!profiles.contains(&Profile::CpuQ8K));
        }
        // the norms of every file are f32
        assert_eq!(
            profiles_for(BackendFamily::Vulkan, GGML_F32),
            Some(&[Profile::Raw][..])
        );
        for t in [GGML_F16, GGML_BF16, GGML_Q4_0, GGML_Q4_1, GGML_Q2_K] {
            assert_eq!(profiles_for(BackendFamily::Vulkan, t), None);
        }
    }

    /// The CPU may compute the head of a Vulkan stage, so the head has every
    /// profile that the CPU has for the type.
    #[test]
    fn a_vulkan_head_may_have_the_rounding_of_the_cpu() {
        use Profile::{CpuQ8, CpuQ8K, F16, Raw};
        let vulkan = |t| head_profiles_for(BackendFamily::Vulkan, t).unwrap();
        assert_eq!(vulkan(GGML_Q8_0), [Raw, F16, CpuQ8]);
        assert_eq!(vulkan(GGML_Q6_K), [Raw, F16, CpuQ8, CpuQ8K]);
        for t in [GGML_Q8_0, GGML_Q6_K] {
            for profile in head_profiles_for(BackendFamily::Cpu, t).unwrap() {
                assert!(vulkan(t).contains(profile));
            }
        }
    }

    /// CUDA and ROCm sum f16 products in half precision and run BLAS with a
    /// 16-bit compute type, which no profile models: an honest node failed
    /// every audit. bf16 was not qualified there either.
    #[test]
    fn cuda_and_rocm_have_no_profile_for_16_bit_float_weights() {
        for family in [BackendFamily::Cuda, BackendFamily::Rocm] {
            for weight_type in [GGML_F16, GGML_BF16] {
                assert_eq!(profiles_for(family, weight_type), None);
            }
        }
    }

    #[test]
    fn the_first_unprofiled_tensor_is_named() {
        let tensors = [
            ("blk.0.attn_q.weight", GGML_Q8_0),
            ("blk.0.attn_k.weight", GGML_F16),
            ("blk.0.attn_v.weight", GGML_Q4_1),
        ];
        assert_eq!(unprofiled(BackendFamily::Cpu, tensors[..2].to_vec()), None);
        let cpu = unprofiled(BackendFamily::Cpu, tensors.to_vec()).unwrap();
        assert!(cpu.contains("q4_1 weights (blk.0.attn_v.weight)"), "{cpu}");
        let cuda = unprofiled(BackendFamily::Cuda, tensors.to_vec()).unwrap();
        assert!(
            cuda.contains("f16 weights (blk.0.attn_k.weight) on Cuda"),
            "{cuda}"
        );
    }

    #[test]
    fn rocm_profile_table_matches_measured_coverage() {
        for backend in ["ROCm0", "ROCm1"] {
            assert_eq!(BackendFamily::of(backend), Some(BackendFamily::Rocm));
        }
        assert_eq!(
            profiles_for(BackendFamily::Rocm, GGML_F32),
            Some(&[Profile::Raw][..])
        );
        assert_eq!(
            profiles_for(BackendFamily::Rocm, GGML_Q8_0),
            Some(
                &[
                    Profile::Q8DivHalf,
                    Profile::Q8MulHalf,
                    Profile::Q8MulF32,
                    Profile::Raw
                ][..]
            )
        );
        for t in [GGML_Q4_K, GGML_Q5_K] {
            let profiles = profiles_for(BackendFamily::Rocm, t).unwrap();
            assert!(profiles.contains(&Profile::Q8DivHalf));
            assert!(profiles.contains(&Profile::Q8MulHalfSums));
            assert!(profiles.contains(&Profile::Q8MulHalfSumsDp4a));
            assert!(profiles.contains(&Profile::Raw));
            assert!(unprofiled_head(BackendFamily::Rocm, "output.weight", t).is_some());
        }
        for t in [GGML_Q5_0, GGML_Q3_K, GGML_Q6_K, GGML_IQ4_NL, GGML_IQ4_XS] {
            assert_eq!(
                profiles_for(BackendFamily::Rocm, t),
                Some(&[Profile::Q8DivHalf, Profile::Q8MulF32, Profile::Raw][..])
            );
        }
        assert_eq!(
            profiles_for(BackendFamily::Rocm, GGML_Q4_0),
            Some(&[Profile::Q8DivHalf, Profile::Q8MulHalf, Profile::Raw][..])
        );
        for head in [GGML_F32, GGML_Q8_0, GGML_Q6_K] {
            assert_eq!(
                unprofiled_head(BackendFamily::Rocm, "output.weight", head),
                None
            );
        }
        for excluded in [GGML_F16, GGML_BF16, GGML_Q2_K, GGML_Q4_1, GGML_Q5_1] {
            assert_eq!(profiles_for(BackendFamily::Rocm, excluded), None);
            assert!(unprofiled_head(BackendFamily::Rocm, "output.weight", excluded).is_some());
        }
    }
}
