//! Lets later stages reuse a conversation's prompt without its token ids.
//!
//! Stages compute from activations, but a prompt cache needs something to
//! recognise a prompt by. Stage 0 sends a label for each token, made from the
//! request's cache key and every token up to that one. Two prompts with the
//! same key share labels for exactly as long as they are the same, and labels
//! from different keys never match, so a cache cannot be probed with a guess
//! of somebody else's text. A repeated word gets a new label each time.
//!
//! The labels are only as private as the key is hard to guess: a client that
//! wants its text kept from later stages sends a random `prompt_cache_key`.

const KEY_CONTEXT: &str = "skippy 2026-12-27 prompt cache labels v1";

/// One label for each of `token_ids`. Never zero, which stands for a token
/// id that was withheld, nor negative, which stands for no token.
pub(in crate::frontend) fn prompt_labels(cache_key: &str, token_ids: &[i32]) -> Vec<i32> {
    let key = blake3::derive_key(KEY_CONTEXT, cache_key.as_bytes());
    let mut chain = [0; 32];
    token_ids
        .iter()
        .map(|token| {
            let mut hasher = blake3::Hasher::new_keyed(&key);
            hasher.update(&chain);
            hasher.update(&token.to_le_bytes());
            chain = *hasher.finalize().as_bytes();
            let word = i32::from_le_bytes([chain[0], chain[1], chain[2], chain[3]]);
            (word & i32::MAX).max(1)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::prompt_labels;

    #[test]
    fn a_longer_prompt_keeps_the_labels_of_its_start() {
        let first = prompt_labels("chat", &[5, 6, 7]);
        let next = prompt_labels("chat", &[5, 6, 7, 8, 9]);
        assert_eq!(first[..], next[..3]);
    }

    #[test]
    fn labels_differ_from_the_first_changed_token_on() {
        let one = prompt_labels("chat", &[5, 6, 7, 8]);
        let other = prompt_labels("chat", &[5, 9, 7, 8]);
        assert_eq!(one[0], other[0]);
        assert!(one[1..].iter().zip(&other[1..]).all(|(a, b)| a != b));
    }

    #[test]
    fn another_key_shares_no_label() {
        let one = prompt_labels("chat", &[5, 6, 7]);
        let other = prompt_labels("other chat", &[5, 6, 7]);
        assert!(one.iter().zip(&other).all(|(a, b)| a != b));
    }

    #[test]
    fn labels_hide_repeated_tokens_and_are_never_a_placeholder() {
        let labels = prompt_labels("chat", &[0; 2_000]);
        assert!(labels.iter().all(|label| *label > 0));
        let distinct: std::collections::BTreeSet<_> = labels.iter().collect();
        assert_eq!(distinct.len(), labels.len());
    }
}
