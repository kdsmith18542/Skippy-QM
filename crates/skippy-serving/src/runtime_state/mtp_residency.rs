//! What a stage loads when it does not draft with the model's own MTP head.

use anyhow::{Context, Result};
use skippy_protocol::StageConfig;
use std::collections::BTreeSet;

/// The tensors a stage loads and the execution contract that accounts for them.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct StageResidency {
    pub(super) resident_tensor_names: Vec<String>,
    pub(super) execution_contract: String,
}

/// The admitted residency of a stage, without the tensors that only the
/// integrated MTP head reads unless `integrated_mtp` is set.
///
/// The final stage of a model with an MTP head is admitted with that head and
/// everything it reads, such as the token embeddings, because the plan does not
/// say whether the stage will draft. A stage that does not draft never builds
/// the head's graph, so its tensors would only take memory. Loading checks that
/// the resident tensors are exactly those the contract lists, so the head leaves
/// both. A tensor that the stage's own layers read, or that a draft beside it
/// borrows, stays.
pub(super) fn stage_residency(
    config: &StageConfig,
    integrated_mtp: bool,
) -> Result<StageResidency> {
    let mut residency = StageResidency {
        resident_tensor_names: config.resident_tensor_names.clone(),
        execution_contract: config.execution_contract.clone(),
    };
    if integrated_mtp
        || config.resident_tensor_names.is_empty()
        || config.execution_contract.is_empty()
    {
        return Ok(residency);
    }
    let mut contract: serde_json::Value = serde_json::from_str(&config.execution_contract)
        .context("parse the stage execution contract")?;
    let heads = contract
        .get("mtp")
        .and_then(serde_json::Value::as_array)
        .context("the stage execution contract has no list of MTP heads")?;
    if heads.is_empty() {
        return Ok(residency);
    }
    let mut unused = BTreeSet::new();
    for head in heads {
        unused.extend(tensor_names(&head["parameters"])?);
    }
    for reader in ["decoder", "decoder_embeddings", "borrowed"] {
        if let Some(read) = contract.get(reader) {
            for name in tensor_names(read)? {
                unused.remove(&name);
            }
        }
    }
    residency
        .resident_tensor_names
        .retain(|name| !unused.contains(name));
    contract["mtp"] = serde_json::Value::Array(Vec::new());
    residency.execution_contract = contract.to_string();
    Ok(residency)
}

fn tensor_names(value: &serde_json::Value) -> Result<Vec<String>> {
    serde_json::from_value(value.clone())
        .context("a tensor list in the stage execution contract is not a list of names")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const HEAD: &str = "blk.4.nextn.eh_proj.weight";

    /// The final stage of a four-layer model with one MTP head that reads the
    /// token embeddings and the output head.
    fn final_stage(contract_extra: serde_json::Value) -> StageConfig {
        let mut contract = json!({
            "version": 1,
            "layer_start": 2,
            "layer_end": 4,
            "decoder": ["blk.2.attn_q.weight", "blk.3.attn_q.weight", "output.weight"],
            "mtp": [{"offset": 0, "parameters": [HEAD, "output.weight", "token_embd.weight"]}],
        });
        for (key, value) in contract_extra.as_object().unwrap() {
            contract[key] = value.clone();
        }
        StageConfig {
            layer_start: 2,
            layer_end: 4,
            resident_tensor_names: [
                "blk.2.attn_q.weight",
                "blk.3.attn_q.weight",
                HEAD,
                "output.weight",
                "token_embd.weight",
            ]
            .map(str::to_string)
            .to_vec(),
            execution_contract: contract.to_string(),
            ..StageConfig::default()
        }
    }

    fn assert_unchanged(config: &StageConfig, integrated_mtp: bool) {
        assert_eq!(
            stage_residency(config, integrated_mtp).unwrap(),
            StageResidency {
                resident_tensor_names: config.resident_tensor_names.clone(),
                execution_contract: config.execution_contract.clone(),
            }
        );
    }

    #[test]
    fn a_stage_that_does_not_draft_leaves_out_what_only_the_mtp_head_reads() {
        let residency = stage_residency(&final_stage(json!({})), false).unwrap();

        assert_eq!(
            residency.resident_tensor_names,
            [
                "blk.2.attn_q.weight",
                "blk.3.attn_q.weight",
                "output.weight"
            ]
        );
        let contract: serde_json::Value =
            serde_json::from_str(&residency.execution_contract).unwrap();
        assert_eq!(contract["mtp"], json!([]));
        assert_eq!(contract["decoder"], json!(residency.resident_tensor_names));
        assert_eq!(contract["layer_start"], 2);
    }

    #[test]
    fn a_drafting_stage_loads_its_mtp_head() {
        assert_unchanged(&final_stage(json!({})), true);
    }

    #[test]
    fn tensors_with_another_reader_stay() {
        for reader in ["borrowed", "decoder_embeddings"] {
            let config = final_stage(json!({ reader: ["token_embd.weight"] }));
            let residency = stage_residency(&config, false).unwrap();
            assert_eq!(
                residency.resident_tensor_names,
                [
                    "blk.2.attn_q.weight",
                    "blk.3.attn_q.weight",
                    "output.weight",
                    "token_embd.weight"
                ],
                "{reader}"
            );
        }
    }

    #[test]
    fn stages_without_an_mtp_head_are_left_alone() {
        assert_unchanged(&final_stage(json!({ "mtp": [] })), false);
        assert_unchanged(&StageConfig::default(), false);
    }

    #[test]
    fn a_malformed_contract_is_an_error() {
        let mut config = final_stage(json!({}));
        config.execution_contract = "{".to_string();
        assert!(stage_residency(&config, false).is_err());
        assert!(stage_residency(&final_stage(json!({ "mtp": [{}] })), false).is_err());
    }
}
