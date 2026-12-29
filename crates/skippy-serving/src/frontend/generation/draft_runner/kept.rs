//! What a draft model still holds of the last reply, and who may build on it.
//!
//! A follow-up starts with the conversation the draft model has just read, so
//! only the new part needs computing. The draft session holds one conversation.
//! It is reused under the cache namespace that wrote it and no other: a request
//! that is faster because of somebody else's text would show what that text was.

use super::DraftRunner;
use anyhow::{Context, Result};
use skippy_protocol::StageConfig;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
pub(super) struct KeptReply {
    /// The namespace of the reply whose tokens the session holds, if a later
    /// reply may reuse them.
    namespace: Option<String>,
    /// When the session last computed something, until it is wiped.
    used_at: Option<Instant>,
    idle_limit: Option<Duration>,
    /// The idle limit promises that kept text is overwritten, which not every
    /// model's state allows.
    wipeable: bool,
}

impl KeptReply {
    /// `wipe` overwrites the state of the new, empty session and says whether
    /// the engine can. It touches all of that memory, so it runs only when an
    /// idle limit needs the answer.
    pub(super) fn new(config: &StageConfig, wipe: impl FnOnce() -> bool) -> Self {
        let idle_limit = config
            .kv_cache
            .as_ref()
            .and_then(|cache| cache.idle_limit_secs)
            .map(|secs| Duration::from_secs(secs.get()));
        Self {
            idle_limit,
            wipeable: idle_limit.is_some() && wipe(),
            ..Self::default()
        }
    }

    /// Whether a reply in `namespace` may build on what the session holds.
    fn may_reuse(&self, namespace: Option<&str>, now: Instant) -> bool {
        namespace.is_some() && self.namespace.as_deref() == namespace && !self.is_idle(now)
    }

    fn is_idle(&self, now: Instant) -> bool {
        match (self.idle_limit, self.used_at) {
            (Some(limit), Some(used)) => now.saturating_duration_since(used) >= limit,
            _ => false,
        }
    }

    fn keep_for(&mut self, namespace: Option<&str>) {
        self.namespace = namespace
            .filter(|_| self.idle_limit.is_none() || self.wipeable)
            .map(ToString::to_string);
    }

    /// Keep nothing for a later reply: the session may no longer hold what the
    /// bookkeeping says.
    pub(super) fn distrust(&mut self) {
        self.namespace = None;
    }

    pub(super) fn touch(&mut self) {
        self.used_at = Some(Instant::now());
    }
}

impl DraftRunner {
    /// Brings the draft session to a new reply's context and returns how many
    /// of its tokens were already there. `namespace` is the request's cache
    /// namespace, or `None` when nothing may be kept for a later reply.
    pub(in crate::frontend) fn start_reply(
        &mut self,
        namespace: Option<&str>,
        context_tokens: &[i32],
    ) -> Result<usize> {
        let reuse = self.kept.may_reuse(namespace, Instant::now());
        self.kept.distrust();
        let reused = if reuse {
            let shared = self.synced.shared_len(context_tokens);
            self.sync_to_context(context_tokens)?;
            shared
        } else {
            self.reset_to_context(context_tokens)?;
            0
        };
        self.kept.keep_for(namespace);
        Ok(reused)
    }

    /// Drops what the session holds and overwrites it.
    fn forget(&mut self) -> Result<()> {
        self.kept.distrust();
        self.synced.forget();
        self.session.reset().context("reset idle draft session")?;
        if self.kept.wipeable {
            // SAFETY: `&mut self` is the only way to the draft model, and its
            // one session has just been reset.
            unsafe { self._model.wipe_unused_state(true) }
                .context("overwrite the state of the draft model")?;
        }
        self.kept.used_at = None;
        Ok(())
    }

    fn forget_if_idle(&mut self, now: Instant) -> Result<bool> {
        if !self.kept.is_idle(now) {
            return Ok(false);
        }
        self.forget().map(|()| true)
    }
}

/// Forgets what the draft model holds once no reply used it for the idle limit,
/// on a thread that ends with the draft model. Does nothing without a limit.
pub(in crate::frontend) fn start_draft_sweeps(draft: &Arc<Mutex<DraftRunner>>) -> Result<()> {
    let Some(limit) = lock(draft).kept.idle_limit else {
        return Ok(());
    };
    let interval = crate::kv_integration::idle_sweep_interval(limit);
    let draft = Arc::downgrade(draft);
    std::thread::Builder::new()
        .name("draft-state-sweep".to_string())
        .spawn(move || {
            loop {
                std::thread::sleep(interval);
                let Some(draft) = draft.upgrade() else {
                    return;
                };
                // The next sweep tries again; nothing is reused meanwhile.
                if let Err(error) = lock(&draft).forget_if_idle(Instant::now()) {
                    let _ = skippy_events::diagnostics::emit(
                        skippy_events::diagnostics::ServingDiagnostic::Warning {
                            message: "Could not forget the draft model's idle state".to_string(),
                            context: Some(format!("{error:#}")),
                        },
                    );
                }
            }
        })
        .context("start the draft state sweep")?;
    Ok(())
}

fn lock(draft: &Mutex<DraftRunner>) -> std::sync::MutexGuard<'_, DraftRunner> {
    draft.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kept(idle_limit: Option<u64>, wipeable: bool) -> KeptReply {
        KeptReply {
            idle_limit: idle_limit.map(Duration::from_secs),
            wipeable,
            ..KeptReply::default()
        }
    }

    #[test]
    fn the_engine_is_asked_to_overwrite_only_under_an_idle_limit() {
        let state = KeptReply::new(&StageConfig::default(), || panic!("no limit is set"));
        assert_eq!(state.idle_limit, None);
    }

    #[test]
    fn only_the_namespace_that_wrote_the_state_reuses_it() {
        let mut state = kept(None, false);
        let now = Instant::now();
        assert!(!state.may_reuse(Some("a"), now));
        state.keep_for(Some("a"));
        assert!(state.may_reuse(Some("a"), now));
        assert!(!state.may_reuse(Some("b"), now));
        assert!(!state.may_reuse(None, now));
    }

    #[test]
    fn a_reply_without_a_namespace_leaves_nothing_to_reuse() {
        let mut state = kept(None, false);
        state.keep_for(Some("a"));
        state.keep_for(None);
        assert!(!state.may_reuse(Some("a"), Instant::now()));
        assert!(!state.may_reuse(None, Instant::now()));
    }

    #[test]
    fn a_failed_step_leaves_nothing_to_reuse() {
        let mut state = kept(None, false);
        state.keep_for(Some("a"));
        state.distrust();
        assert!(!state.may_reuse(Some("a"), Instant::now()));
    }

    #[test]
    fn state_past_the_idle_limit_is_not_reused() {
        let mut state = kept(Some(300), true);
        state.touch();
        state.keep_for(Some("a"));
        let used = state.used_at.unwrap();
        assert!(state.may_reuse(Some("a"), used + Duration::from_secs(299)));
        assert!(!state.may_reuse(Some("a"), used + Duration::from_secs(300)));
        assert!(state.is_idle(used + Duration::from_secs(300)));
    }

    #[test]
    fn state_that_cannot_be_overwritten_is_not_kept_under_an_idle_limit() {
        let mut state = kept(Some(300), false);
        state.touch();
        state.keep_for(Some("a"));
        assert!(!state.may_reuse(Some("a"), Instant::now()));
    }

    /// Run with a small GGUF draft model:
    ///
    /// ```text
    /// SKIPPY_DRAFT_SYNC_TEST_MODEL=/path/model.gguf cargo test -p skippy-serving \
    ///   a_follow_up_reuses_only_its_own_chat_with_a_real_model --lib -- --ignored
    /// ```
    #[test]
    #[ignore = "requires SKIPPY_DRAFT_SYNC_TEST_MODEL; run explicitly with --ignored"]
    fn a_follow_up_reuses_only_its_own_chat_with_a_real_model() -> Result<()> {
        skippy_runtime::test_support::require_native_runtime();
        let model = std::env::var_os("SKIPPY_DRAFT_SYNC_TEST_MODEL")
            .context("SKIPPY_DRAFT_SYNC_TEST_MODEL is required for this ignored test")?;
        let config = StageConfig {
            ctx_size: 256,
            n_gpu_layers: 0,
            mmap: Some(true),
            kv_cache: Some(serde_json::from_value(serde_json::json!({
                "mode": "lookup-record", "max_entries": 8, "min_tokens": 1,
                "idle_limit_secs": 300,
            }))?),
            ..StageConfig::default()
        };
        let open = || {
            let speculative = crate::SpeculativeDecodeConfig::default();
            DraftRunner::open(model.as_ref(), &config, Some(0), 4, &speculative)
        };
        let first = (0..60).map(|at| 100 + at * 37 % 5000).collect::<Vec<_>>();
        let follow_up = [&first[..], &[7, 8, 9, 10]].concat();

        let mut fresh = open()?;
        fresh.reset_to_context(&follow_up)?;
        let expected = fresh.propose(10, 4)?;
        drop(fresh);

        let mut draft = open()?;
        assert!(draft.kept.wipeable);
        assert_eq!(draft.start_reply(Some("a"), &first)?, 0);
        // Guesses past the prompt that the follow-up does not contain.
        draft.propose(first[59], 4)?;
        assert_eq!(draft.start_reply(Some("a"), &follow_up)?, 60);
        assert_eq!(draft.propose(10, 4)?, expected);

        assert_eq!(draft.start_reply(Some("b"), &follow_up)?, 0);
        assert_eq!(draft.propose(10, 4)?, expected);
        assert_eq!(draft.start_reply(None, &follow_up)?, 0);
        assert_eq!(draft.start_reply(None, &follow_up)?, 0);

        draft.start_reply(Some("a"), &first)?;
        draft.forget()?;
        assert!(draft.synced.tokens.is_empty());
        assert_eq!(draft.start_reply(Some("a"), &follow_up)?, 0);
        assert_eq!(draft.propose(10, 4)?, expected);

        let now = Instant::now();
        assert!(!draft.forget_if_idle(now + Duration::from_secs(290))?);
        assert!(draft.forget_if_idle(now + Duration::from_secs(301))?);
        assert!(!draft.forget_if_idle(now + Duration::from_secs(900))?);
        Ok(())
    }
}
