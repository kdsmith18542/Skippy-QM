//! Keeps the token ids of a verify window from the stages that relay it.
//!
//! The final stage needs a window's guesses to stop sampling at the first one
//! that is wrong. Stage 0 gives it a random key for the request on the
//! prediction return connection, which the final stage opens to stage 0 and
//! no other stage carries, and masks the ids with a pad made from that key.

use std::io::Read;
use std::net::TcpStream;
use std::time::Duration;

use anyhow::{Context, Result};
use skippy_protocol::binary::StageWireMessage;

const KEY_WAIT: Duration = Duration::from_secs(5);

/// One request's key. Deliberately not `Debug`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct GuessKey([u8; 32]);

impl GuessKey {
    pub(crate) fn random() -> Self {
        let mut key = [0; 32];
        rand::Rng::fill_bytes(&mut rand::rng(), &mut key);
        Self(key)
    }

    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Reads the key stage 0 wrote on the return connection. Nothing else is
    /// sent in that direction once the connection is open.
    pub(crate) fn receive(stream: &mut TcpStream) -> Result<Self> {
        let mut key = [0; 32];
        stream
            .set_read_timeout(Some(KEY_WAIT))
            .context("bound the wait for the guess key")?;
        let read = stream.read_exact(&mut key);
        stream
            .set_read_timeout(None)
            .context("clear the guess key wait")?;
        read.context("read the guess key")?;
        Ok(Self(key))
    }

    /// Masks the window's ids and marks the message as sealed. Windows sent
    /// ahead of their verdicts can share a decode step but not a window id,
    /// so no pad is used twice.
    pub(crate) fn seal(&self, message: &mut StageWireMessage) {
        self.mask(message);
        message.state.current_token = 0;
        message.state.set_token_ids_sealed(true);
    }

    /// Restores the ids of a sealed window.
    pub(crate) fn open(&self, message: &mut StageWireMessage) {
        self.mask(message);
        message.state.current_token = message.tokens.first().copied().unwrap_or(0);
        message.state.set_token_ids_sealed(false);
    }

    fn mask(&self, message: &mut StageWireMessage) {
        let mut hasher = blake3::Hasher::new_keyed(&self.0);
        hasher.update(&message.state.decode_step.to_le_bytes());
        hasher.update(&message.state.seq_id.to_le_bytes());
        let mut pad = hasher.finalize_xof();
        for token in &mut message.tokens {
            let mut bytes = [0; 4];
            pad.fill(&mut bytes);
            *token ^= i32::from_le_bytes(bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_protocol::binary::{StageStateHeader, WireMessageKind};

    fn window(decode_step: i32) -> StageWireMessage {
        let mut message = StageWireMessage::stop_with_identity(1, 2);
        message.kind = WireMessageKind::VerifyWindow;
        message.state = StageStateHeader::new(WireMessageKind::VerifyWindow);
        message.state.decode_step = decode_step;
        message.state.current_token = 11;
        message.tokens = vec![11, 12, 13];
        message.token_count = 3;
        message
    }

    #[test]
    fn a_sealed_window_opens_only_with_its_key() {
        let key = GuessKey::random();
        let mut sealed = window(5);
        key.seal(&mut sealed);
        assert!(sealed.state.token_ids_sealed());
        assert_eq!(sealed.state.current_token, 0);
        assert_eq!(sealed.tokens.len(), 3);
        assert_ne!(sealed.tokens, window(5).tokens);

        let mut wrong = sealed.clone();
        GuessKey::random().open(&mut wrong);
        assert_ne!(wrong.tokens, window(5).tokens);

        key.open(&mut sealed);
        assert!(sealed == window(5));
    }

    #[test]
    fn every_pass_has_its_own_pad() {
        let key = GuessKey::random();
        let (mut first, mut second) = (window(5), window(6));
        key.seal(&mut first);
        key.seal(&mut second);
        assert_ne!(first.tokens, second.tokens);
    }

    #[test]
    fn windows_that_share_a_decode_step_have_different_pads() {
        let key = GuessKey::random();
        let (mut rejected, mut retried) = (window(5), window(5));
        rejected.state.seq_id = 1;
        retried.state.seq_id = 2;
        key.seal(&mut rejected);
        key.seal(&mut retried);
        assert_ne!(rejected.tokens, retried.tokens);
        key.open(&mut retried);
        assert_eq!(retried.tokens, window(5).tokens);
    }
}
