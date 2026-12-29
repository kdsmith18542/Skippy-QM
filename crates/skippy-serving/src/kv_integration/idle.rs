//! Forget prefixes nobody used for a while: drop them, then overwrite what
//! they left in memory. The engine overwrites its own buffers; everything on the
//! heap is zeroed as it is freed, by `zeroing_allocator`.
//!
//! The caches order entries by a counter that moves with every use. Noting the
//! counters at each sweep tells later which entries were last used before then,
//! without a timestamp on each.

use super::*;
use crate::runtime_state::{RuntimeState, panic_recovery::lock_runtime};
use anyhow::Context;
use skippy_protocol::StageKvCacheConfig;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

const SWEEP_SESSION: &str = "kept-state-sweep";

/// The counters of both caches at one sweep.
#[derive(Debug, Clone, Copy)]
struct Mark {
    at: Instant,
    prefixes: u64,
    activations: u64,
}

#[derive(Debug)]
pub(crate) struct IdleLimit {
    limit: Duration,
    marks: Mutex<VecDeque<Mark>>,
}

/// How often to look for state unused for `limit`: it goes at most this late.
pub(crate) fn sweep_interval(limit: Duration) -> Duration {
    (limit / 4).min(Duration::from_secs(30))
}

impl IdleLimit {
    pub(super) fn from_cache(cache: &StageKvCacheConfig) -> Option<Arc<Self>> {
        let limit = Duration::from_secs(cache.idle_limit_secs?.get());
        Some(Arc::new(Self {
            limit,
            marks: Mutex::default(),
        }))
    }

    fn sweep_interval(&self) -> Duration {
        sweep_interval(self.limit)
    }

    /// Note this sweep and return the newest one at least the limit ago:
    /// whatever was last used before it is idle.
    fn advance(&self, now: Mark) -> Option<Mark> {
        let mut marks = self.marks.lock().unwrap_or_else(PoisonError::into_inner);
        let mut idle = None;
        while let Some(mark) = marks
            .front()
            .filter(|mark| now.at.saturating_duration_since(mark.at) >= self.limit)
        {
            idle = Some(*mark);
            marks.pop_front();
        }
        marks.push_back(now);
        idle
    }
}

impl KvStageIntegration {
    /// Sweep on a thread of its own until this cache or its runtime is gone.
    pub(crate) fn start_idle_sweeps(
        self: &Arc<Self>,
        runtime: &Arc<Mutex<RuntimeState>>,
    ) -> Result<()> {
        let Some(interval) = self.idle.as_deref().map(IdleLimit::sweep_interval) else {
            return Ok(());
        };
        let (kv, runtime) = (Arc::downgrade(self), Arc::downgrade(runtime));
        std::thread::Builder::new()
            .name("kept-state-sweep".to_string())
            .spawn(move || {
                loop {
                    std::thread::sleep(interval);
                    let (Some(kv), Some(runtime)) = (kv.upgrade(), runtime.upgrade()) else {
                        return;
                    };
                    let mut runtime = lock_runtime(&runtime);
                    if let Err(error) = kv.sweep_idle(&mut runtime, Instant::now()) {
                        // The next sweep tries again; nothing kept is reused
                        // for longer because of it.
                        let _ = skippy_events::diagnostics::emit(
                            skippy_events::diagnostics::ServingDiagnostic::Warning {
                                message: "Could not forget idle prefixes".to_string(),
                                context: Some(format!("{error:#}")),
                            },
                        );
                    }
                }
            })
            .context("start the kept state sweep")?;
        Ok(())
    }

    /// Drop what was not used within the limit and overwrite it. Returns how
    /// many prefixes went.
    pub(super) fn sweep_idle(&self, runtime: &mut RuntimeState, now: Instant) -> Result<usize> {
        let Some(idle) = self.idle.as_ref() else {
            return Ok(0);
        };
        let cutoff = idle.advance(Mark {
            at: now,
            prefixes: lock(&self.radix).epoch(),
            activations: lock(&self.activations).epoch(),
        });
        let mut dropped = 0;
        if let Some(cutoff) = cutoff {
            lock(&self.activations).drop_unused_since(cutoff.activations);
            dropped = self.drop_prefixes_unused_since(runtime, cutoff.prefixes)?;
        }
        // Overwriting takes time in step with the pool, so ended replies wait
        // for the limit too instead of being overwritten one by one.
        let overdue = runtime
            .cells_freed_at
            .is_some_and(|freed| now.saturating_duration_since(freed) >= idle.limit);
        if dropped > 0 || overdue {
            runtime
                .wipe_unused_state()
                .context("overwrite the state of dropped prefixes")?;
        }
        Ok(dropped)
    }

    fn drop_prefixes_unused_since(&self, runtime: &mut RuntimeState, epoch: u64) -> Result<usize> {
        let mut radix = lock(&self.radix);
        let unused = radix
            .unreferenced_resident_snapshot()
            .into_iter()
            .filter(|entry| entry.last_used <= epoch)
            .collect::<Vec<_>>();
        if unused.is_empty() {
            return Ok(0);
        }
        // The engine drops a prefix through a session. Borrow a running one,
        // since a stage may have no lane to spare.
        #[cfg(test)]
        let native = !runtime.is_modelless_for_test();
        #[cfg(not(test))]
        let native = true;
        let running = runtime.active_session_id();
        let borrows_lane = native && running.is_none();
        let session = running.as_deref().unwrap_or(SWEEP_SESSION);
        if borrows_lane {
            runtime.ensure_session_active(session)?;
        }
        let mut sequences = lock_resident_sequences(&self.resident_sequences);
        let result = unused.iter().try_for_each(|entry| {
            if native {
                self.release_native_prefix(runtime, session, entry)?;
            }
            let removed = radix
                .evict_resident_candidate(&entry.namespace, &entry.tokens)
                .context("an idle prefix changed while it was dropped")?;
            sequences.release(removed.value.seq_id)
        });
        if borrows_lane {
            runtime.drop_session_timed(session)?;
        }
        result.map(|()| unused.len())
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_protocol::StageConfig;

    const LIMIT: u64 = 300;

    fn kept() -> KvStageIntegration {
        let config = StageConfig {
            ctx_size: 4096,
            lane_count: 1,
            kv_cache: Some(
                serde_json::from_value(serde_json::json!({
                    "mode": "lookup-record", "max_entries": 8, "min_tokens": 1,
                    "idle_limit_secs": LIMIT,
                }))
                .unwrap(),
            ),
            ..StageConfig::default()
        };
        KvStageIntegration::from_test_state(&config, ModelStateKind::Dense)
            .unwrap()
            .expect("cache enabled")
    }

    fn keep(kv: &KvStageIntegration, tokens: &[i32]) {
        let seq_id = lock_resident_sequences(&kv.resident_sequences)
            .allocate()
            .unwrap();
        lock(&kv.radix)
            .insert_resident(
                "chat",
                tokens,
                1,
                RadixResidentEntry {
                    page_id: "page".into(),
                    seq_id,
                    token_count: tokens.len() as u64,
                    recompute_cost: 1,
                    retention_priority: 0,
                },
            )
            .unwrap();
    }

    fn entries(kv: &KvStageIntegration) -> usize {
        lock(&kv.radix).stats().resident_entries
    }

    #[test]
    fn a_prefix_goes_once_nobody_used_it_for_the_limit() {
        let kv = kept();
        let mut runtime = RuntimeState::new_modelless_with_capacity_for_test(1, 4096);
        let start = Instant::now();
        let at = |secs| start + Duration::from_secs(secs);
        keep(&kv, &[1, 2, 3]);
        keep(&kv, &[4, 5, 6]);
        assert_eq!(kv.sweep_idle(&mut runtime, at(0)).unwrap(), 0);
        assert_eq!(kv.sweep_idle(&mut runtime, at(200)).unwrap(), 0);
        lock(&kv.radix).lookup_resident("chat", &[4, 5, 6]);
        assert_eq!(kv.sweep_idle(&mut runtime, at(299)).unwrap(), 0);
        assert_eq!(kv.sweep_idle(&mut runtime, at(300)).unwrap(), 1);
        assert_eq!(entries(&kv), 1);
        assert_eq!(kv.sweep_idle(&mut runtime, at(599)).unwrap(), 1);
        assert_eq!(entries(&kv), 0);
        assert_eq!(runtime.cells_freed_at, None);
    }

    #[test]
    fn a_prefix_in_use_stays() {
        let kv = kept();
        let mut runtime = RuntimeState::new_modelless_with_capacity_for_test(1, 4096);
        keep(&kv, &[1, 2, 3]);
        lock(&kv.radix).acquire_resident("chat", &[1, 2, 3]);
        let start = Instant::now();
        kv.sweep_idle(&mut runtime, start).unwrap();
        let later = start + Duration::from_secs(LIMIT);
        assert_eq!(kv.sweep_idle(&mut runtime, later).unwrap(), 0);
        assert_eq!(entries(&kv), 1);
    }

    #[test]
    fn what_an_ended_reply_left_is_overwritten_after_the_limit() {
        let kv = kept();
        let mut runtime = RuntimeState::new_modelless_with_capacity_for_test(1, 4096);
        let ended = Instant::now();
        runtime.cells_freed_at = Some(ended);
        let soon = ended + Duration::from_secs(LIMIT - 1);
        kv.sweep_idle(&mut runtime, soon).unwrap();
        assert_eq!(runtime.cells_freed_at, Some(ended));
        let later = ended + Duration::from_secs(LIMIT);
        kv.sweep_idle(&mut runtime, later).unwrap();
        assert_eq!(runtime.cells_freed_at, None);
    }
}
