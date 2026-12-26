//! One column check: the opened output of a matmul at one position
//! against the claimed weight rows the client drew, under one rounding
//! profile, repaired when an activation near-tie fails it
//! ([`super::near_ties`]).

use super::rounding_flips::{self, Flip};
use super::{TOLERANCE, activation_scale, block_sums, near_ties, reference_error};
use crate::activation_rounding::{Profile, WeightRounding};
use crate::dequant::MinBlock;

/// One column check: its error, the profile that gave it, and the
/// near-ties a repair rounded the other way ([`near_ties`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct ColumnCheck {
    pub(super) error: f64,
    pub(super) profile: &'static str,
    pub(super) flips: usize,
}

/// The checked weight rows of one output slice, as each profile meets the
/// activation.
pub(super) struct CheckedRows<'a> {
    /// Per checked row: its index and its exact dequantized weights.
    pub(super) rows: Vec<(usize, &'a [f64])>,
    /// The same rows as sub-blocks, for the profiles with block sums.
    pub(super) blocks: Vec<&'a [MinBlock]>,
    /// The same rows decoded with [`WeightRounding::MetalF32`], when needed.
    pub(super) metal_f32: Vec<(usize, &'a [f64])>,
    /// The same rows decoded with [`WeightRounding::MetalF16`], when needed.
    pub(super) metal_f16: Vec<(usize, &'a [f64])>,
    /// The same rows decoded with [`WeightRounding::F16Scale`], when needed.
    pub(super) f16_scale: Vec<(usize, &'a [f64])>,
}

impl CheckedRows<'_> {
    fn rows_for(&self, p: Profile) -> &[(usize, &[f64])] {
        match p.weight_rounding() {
            WeightRounding::Exact => &self.rows,
            WeightRounding::MetalF32 => &self.metal_f32,
            WeightRounding::MetalF16 => &self.metal_f16,
            WeightRounding::F16Scale => &self.f16_scale,
        }
    }

    /// The reference outputs of the checked rows for the activation `x`,
    /// which `p` rounds to `xq`.
    fn references(&self, p: Profile, x: &[f32], xq: &[f64]) -> Vec<(usize, f64)> {
        match p.block_sums() {
            Some(sums) => self
                .rows
                .iter()
                .zip(&self.blocks)
                .map(|(&(r, _), blocks)| (r, block_sums::reference(blocks, x, xq, sums)))
                .collect(),
            None => self
                .rows_for(p)
                .iter()
                .map(|&(r, w)| (r, w.iter().zip(xq).map(|(w, a)| w * a).sum()))
                .collect(),
        }
    }

    /// What `flips` together add to the reference of the `k`-th checked row
    /// for the activation `x`.
    fn effect(&self, p: Profile, x: &[f32], k: usize, flips: &[&Flip]) -> f64 {
        let changes = flips.iter().flat_map(|flip| flip.changes.iter().copied());
        match p.block_sums() {
            Some(sums) => {
                let changes: Vec<_> = changes.collect();
                block_sums::reference_change(self.blocks[k], x, &changes, sums)
            }
            None => {
                let weights = self.rows_for(p)[k].1;
                changes.map(|(i, change)| weights[i] * change).sum()
            }
        }
    }

    /// The column check of `x` against the opened output `y` under `p`,
    /// repaired when a near-tie fails it.
    pub(super) fn check(&self, p: Profile, x: &[f32], y: &[f32]) -> ColumnCheck {
        let xq = p.apply(x);
        let references = self.references(p, x, &xq);
        let floor = activation_scale(self.rows_for(p), &xq);
        let error = reference_error(&references, y, floor);
        let unrepaired = ColumnCheck {
            error,
            profile: p.name(),
            flips: 0,
        };
        if error <= TOLERANCE {
            return unrepaired;
        }
        let flips = rounding_flips::flips(p, x, &xq);
        let effect = |k: usize, taken: &[&Flip]| self.effect(p, x, k, taken);
        near_ties::repair(&references, y, floor, &flips, effect).map_or(unrepaired, |repair| {
            ColumnCheck {
                error: repair.error,
                flips: repair.flips,
                ..unrepaired
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_column_a_near_tie_failed_is_repaired() {
        // d = 0.01: 0.255 lies on the boundary between steps 25 and 26
        let mut x = vec![0.05f32; 32];
        x[0] = 1.27;
        x[5] = 0.255;
        let p = Profile::Q8DivHalf;
        let xq = p.apply(&x);
        let tie = rounding_flips::flips(p, &x, &xq)
            .into_iter()
            .find(|f| f.changes.iter().any(|&(i, _)| i == 5))
            .expect("value 5 is a near-tie");
        let mut node = xq.clone();
        for &(i, change) in &tie.changes {
            node[i] += change;
        }
        let w: Vec<Vec<f64>> = (0..4)
            .map(|r| {
                (0..32)
                    .map(|i| f64::from((r * 7 + i * 3) % 11) * 0.1 - 0.5)
                    .collect()
            })
            .collect();
        let y: Vec<f32> = w
            .iter()
            .map(|row| row.iter().zip(&node).map(|(a, b)| a * b).sum::<f64>() as f32)
            .collect();
        let rows = CheckedRows {
            rows: w
                .iter()
                .enumerate()
                .map(|(r, row)| (r, row.as_slice()))
                .collect(),
            blocks: Vec::new(),
            metal_f32: Vec::new(),
            metal_f16: Vec::new(),
            f16_scale: Vec::new(),
        };
        assert!(reference_error(&rows.references(p, &x, &xq), &y, 0.0) > TOLERANCE);
        let check = rows.check(p, &x, &y);
        assert_eq!(check.flips, 1, "{check:?}");
        assert!(check.error <= near_ties::REPAIRED_TOLERANCE, "{check:?}");

        // other weights are not repaired
        let other: Vec<f32> = y.iter().map(|v| v * 1.05).collect();
        let check = rows.check(p, &x, &other);
        assert_eq!(check.flips, 0);
        assert!(check.error > TOLERANCE);
    }

    #[test]
    fn a_near_tie_is_repaired_through_the_stored_block_sum() {
        // d = 0.01: 0.255 lies on the boundary between steps 25 and 26, and
        // the block sums lie near 32, where f16 steps are 0.03125
        let blocks: Vec<MinBlock> = (0..8)
            .map(|r: i32| MinBlock {
                scale: 0.02,
                min: 0.3 + 0.01 * f64::from(r),
                quants: std::array::from_fn(|i| ((r * 7 + i as i32 * 5) % 32) as _),
            })
            .collect();
        let dequantized: Vec<Vec<f64>> = blocks
            .iter()
            .map(|b| {
                let weight = |&q| b.scale * f64::from(q) - b.min;
                b.quants.iter().map(weight).collect()
            })
            .collect();
        let rows = CheckedRows {
            rows: dequantized.iter().map(Vec::as_slice).enumerate().collect(),
            blocks: blocks.iter().map(std::slice::from_ref).collect(),
            metal_f32: Vec::new(),
            metal_f16: Vec::new(),
            f16_scale: Vec::new(),
        };
        for p in [
            Profile::Q8MulHalfSums,
            Profile::Q8MulHalfSumsDp4a,
            Profile::VulkanQ8Sums,
            Profile::VulkanQ8SumsVector,
        ] {
            for others in 90..=110 {
                let mut x = vec![others as f32 / 100.0; 32];
                x[0] = 1.27;
                x[5] = 0.255;
                // the node rounds the tie the other way
                let mut node = x.clone();
                let steps = |x: &[f32]| (p.apply(x)[5] / 0.01).round();
                node[5] = if steps(&x) == 25.0 { 0.2551 } else { 0.2549 };
                assert_ne!(steps(&x), steps(&node));
                let y: Vec<f32> = rows
                    .references(p, &node, &p.apply(&node))
                    .iter()
                    .map(|&(_, v)| v as f32)
                    .collect();
                let check = rows.check(p, &x, &y);
                assert!(
                    check.error <= near_ties::REPAIRED_TOLERANCE,
                    "{p:?} {others}: {check:?}"
                );
            }
        }
    }

    #[test]
    fn a_vulkan_q6_k_column_is_checked_with_the_f16_scales() {
        use crate::activation_rounding::Profile::VulkanQ8F16Scale;
        use crate::dequant::dequantize_row_with;
        use crate::ggml_types::GGML_Q6_K;

        let raw: Vec<Vec<u8>> = (0..8)
            .map(|r: usize| {
                let mut block: Vec<u8> = (0..210).map(|i| (i * 37 + r * 101 + 5) as u8).collect();
                block[208..].copy_from_slice(&half::f16::from_f32(0.0123).to_le_bytes());
                block
            })
            .collect();
        let decode = |rounding| -> Vec<Vec<f64>> {
            raw.iter()
                .map(|b| dequantize_row_with(GGML_Q6_K, b, 256, rounding).unwrap())
                .collect()
        };
        let (exact, scaled) = (
            decode(WeightRounding::Exact),
            decode(WeightRounding::F16Scale),
        );
        let rows = CheckedRows {
            rows: exact.iter().map(Vec::as_slice).enumerate().collect(),
            blocks: Vec::new(),
            metal_f32: Vec::new(),
            metal_f16: Vec::new(),
            f16_scale: scaled.iter().map(Vec::as_slice).enumerate().collect(),
        };
        let x: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin()).collect();
        let xq = VulkanQ8F16Scale.apply(&x);
        let y: Vec<f32> = scaled
            .iter()
            .map(|w| w.iter().zip(&xq).map(|(a, b)| a * b).sum::<f64>() as f32)
            .collect();
        assert!(rows.check(VulkanQ8F16Scale, &x, &y).error < 1e-6);
        assert!(rows.check(Profile::CpuQ8, &x, &y).error > 1e-5);
    }
}
