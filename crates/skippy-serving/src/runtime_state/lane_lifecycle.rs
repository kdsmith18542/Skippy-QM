use super::*;
use skippy_runtime::{
    ACTIVATION_FRAME_VERSION, ACTIVATION_MAX_PARTS, ActivationDesc, ActivationPartDesc,
    GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_I32,
};

// An empty metadata string clears chat sampling instead of
// configuring it (the native entry's early-out), so the attach the
// warmup exists to provoke never happened. A minimal grammar-free
// metadata document reaches the real configure path.
const WARMUP_SAMPLING_METADATA: &str = r#"{"grammar":""}"#;

fn build_decode_warmup_requests<'a>(
    lanes: &'a mut [(RuntimeLaneSession, bool)],
    token_ids: &'a [i32],
    input_frame: Option<&'a ActivationFrame>,
    terminal: bool,
    warmup_sampling: &'a SamplingConfig,
) -> Vec<IterationBatchRequest<'a>> {
    let mut requests = Vec::with_capacity(lanes.len());
    for (lane, _) in lanes.iter_mut() {
        // Real requests configure chat sampling through the frontend before
        // their first iteration; that configuration is what attaches the
        // backend sampler and grows the reservation.
        if terminal
            && let Err(error) = lane.session.configure_chat_sampling(
                WARMUP_SAMPLING_METADATA,
                0,
                Some(warmup_sampling),
            )
        {
            tracing::warn!(?error, "serving warmup could not configure chat sampling");
        }
        requests.push(IterationBatchRequest {
            session: &mut lane.session,
            token_ids,
            positions: &[],
            // Real terminal decode steps sample every iteration; warm the
            // shape that includes the sampler's logits row, and attach the
            // samplers so the sampler-aware graph reservation happens here
            // rather than on the first request.
            sampling: terminal.then_some(warmup_sampling),
            input: input_frame,
            sample_last: terminal,
            phase: IterationBatchPhase::Decode,
        });
    }
    requests
}

impl RuntimeState {
    /// Active execution lanes with token state. Sampling configuration alone
    /// reserves a real lane at position zero, but cannot fill a decode wave:
    /// its required cache restore still needs a scheduler turn. This count is
    /// never used for physical lane or KV-capacity admission.
    pub(crate) fn nonempty_active_session_count(&self) -> usize {
        self.sessions
            .keys()
            .filter(|id| {
                self.session_token_counts
                    .get(*id)
                    .is_some_and(|&tokens| tokens > 0)
            })
            .count()
    }

    pub fn prewarm_idle_sessions(
        &mut self,
        target_idle_sessions: usize,
    ) -> Result<RuntimeSessionStats> {
        // A System One read claims the model's execution lane itself; an idle
        // session parked on it would make every read fail as busy. Drain any
        // retained sessions defensively and keep the pool capped at zero so a
        // later non-System-One request cannot park a lane again.
        let target_idle_sessions = if self.serves_system_one() {
            self.disable_idle_sessions();
            0
        } else {
            capped_target_idle_sessions(target_idle_sessions, self.max_idle_sessions)
        };
        self.complete_parked_session_ends();
        while self.idle_sessions.len() < target_idle_sessions {
            if self.sessions.len() + self.idle_sessions.len() >= self.lane_count as usize {
                break;
            }
            let lane_session = self.create_lane_session()?;
            self.idle_sessions.push(lane_session);
        }
        Ok(self.session_stats())
    }

    /// BigHead and DiffusionGemma claim their own execution lane for System One.
    pub(crate) fn serves_system_one(&self) -> bool {
        self.model.has_bighead() || self.model.system_one_canvas_length().is_ok()
    }

    /// Whether this loaded runtime can execute the System One endpoint, not
    /// merely whether its model has a decision canvas.
    pub(crate) fn supports_system_one_endpoint(&self) -> bool {
        system_one_endpoint_is_runnable(
            self.serves_system_one(),
            self.model.supports_causal_readout(),
            self.model.input_activation_boundary().is_some(),
            self.model.output_activation_boundary().is_some(),
            self.lane_count,
        )
    }

    fn disable_idle_sessions(&mut self) {
        while let Some(lane_session) = self.idle_sessions.pop() {
            let lane_index = lane_session.index;
            drop(lane_session);
            self.free_lane_indices.push(lane_index);
        }
        self.max_idle_sessions = Some(0);
    }

    pub(crate) fn warmup_generation_graph(&mut self) -> Result<bool> {
        if !self.can_warm_generation_graph() {
            return Ok(false);
        }
        let token_id = self
            .model
            .tokenize("", true)?
            .into_iter()
            .next()
            .unwrap_or(0);
        // Binary startup may already have parked every native lane in the idle
        // pool. Borrow a clean session instead of requesting an extra lane.
        self.complete_parked_session_ends();
        let Some(borrowed) = self.borrow_clean_lane()? else {
            bail!("all execution lanes are busy");
        };
        let mut lane = borrowed.lane;
        let staged = self.has_staged_activation_boundaries();
        let result = if staged {
            (|| -> Result<()> {
                let input_frame = self.warmup_input_frame(1)?;
                let token_ids = [if input_frame.is_some() { 0 } else { token_id }];
                let request = IterationBatchRequest {
                    session: &mut lane.session,
                    token_ids: &token_ids,
                    positions: &[],
                    sampling: None,
                    input: input_frame.as_ref(),
                    sample_last: self.is_terminal_warmup_stage(),
                    phase: IterationBatchPhase::Decode,
                };
                StageSession::iteration_batch_sampled(&mut [request])?;
                lane.session.reset()
            })()
        } else {
            lane.session
                .decode_step(token_id)
                .and_then(|_| lane.session.reset())
        };
        self.park_borrowed_lane(
            BorrowedLane {
                lane,
                from_pool: borrowed.from_pool,
            },
            result.is_ok(),
        );
        result?;
        Ok(true)
    }

    /// Whether [`Self::warmup_generation_graph`] can run for this runtime.
    fn can_warm_generation_graph(&self) -> bool {
        // Prewarming invokes a decode step. Encode-only models cannot decode,
        // and encoder-decoder models must encode a source first. Staged causal
        // slices are supported with a synthetic input activation frame.
        if !matches!(
            self.model.workload_info().map(|info| info.kind),
            Ok(ModelWorkload::CausalGeneration)
        ) {
            return false;
        }
        // DiffusionGemma runs non-causally with no KV memory, so a decode
        // step has no graph to warm and the reset would fail.
        !self.serves_system_one()
    }

    fn has_staged_activation_boundaries(&self) -> bool {
        self.model.input_activation_boundary().is_some()
            || self.model.output_activation_boundary().is_some()
    }

    fn is_terminal_warmup_stage(&self) -> bool {
        self.model.output_activation_boundary().is_none()
    }

    fn warmup_input_frame(&self, token_count: usize) -> Result<Option<ActivationFrame>> {
        let Some(boundary) = self.model.input_activation_boundary() else {
            return Ok(None);
        };
        let token_count = u32::try_from(token_count).context("warmup token count exceeds u32")?;
        self.warmup_activation_frame(boundary, token_count)
            .map(Some)
    }

    fn warmup_activation_frame(
        &self,
        boundary: ActivationBoundaryDesc,
        token_count: u32,
    ) -> Result<ActivationFrame> {
        let expected_parts = boundary.parts()?;
        if token_count == 0 {
            bail!("warmup activation frame requires at least one token");
        }
        let mut parts = [ActivationPartDesc::default(); ACTIVATION_MAX_PARTS];
        let mut payload_bytes = 0_u64;
        for (index, expected) in expected_parts.iter().enumerate() {
            let element_bytes = match expected.ggml_type {
                GGML_TYPE_F32 | GGML_TYPE_I32 => 4_u64,
                GGML_TYPE_F16 | 30 => 2_u64,
                other => bail!("warmup activation frame does not support ggml type {other}"),
            };
            let rank =
                usize::try_from(expected.rank).context("activation part rank exceeds usize")?;
            if rank == 0 || rank > 4 {
                bail!("activation part rank {rank} is invalid");
            }
            let token_axis = usize::try_from(expected.token_axis)
                .context("activation part token axis is negative")?;
            if token_axis >= rank {
                bail!("activation part token axis {token_axis} is outside rank {rank}");
            }
            let mut dimensions = [0_i64; 4];
            for dimension in 0..rank {
                dimensions[dimension] = if dimension == token_axis {
                    i64::from(token_count)
                } else if expected.dimensions[dimension] > 0 {
                    expected.dimensions[dimension]
                } else {
                    1
                };
            }
            let mut byte_strides = [0_u64; 4];
            let mut stride = element_bytes;
            for dimension in 0..rank {
                byte_strides[dimension] = stride;
                let extent = u64::try_from(dimensions[dimension])
                    .context("activation part dimension is negative")?;
                stride = stride
                    .checked_mul(extent)
                    .context("activation part byte count overflows")?;
            }
            let part_bytes = stride;
            let next = payload_bytes
                .checked_add(part_bytes)
                .context("activation payload byte count overflows")?;
            parts[index] = ActivationPartDesc {
                identity: expected.identity,
                ggml_type: expected.ggml_type,
                rank: expected.rank,
                token_axis: expected.token_axis,
                flags: expected.flags,
                dimensions,
                byte_strides,
                payload_offset: payload_bytes,
                payload_bytes: part_bytes,
            };
            payload_bytes = next;
        }
        let payload_len =
            usize::try_from(payload_bytes).context("activation payload exceeds usize")?;
        Ok(ActivationFrame {
            desc: ActivationDesc {
                version: ACTIVATION_FRAME_VERSION,
                producer_stage_index: 0,
                layer_start: 0,
                layer_end: i32::try_from(self.layer_start)
                    .context("layer start exceeds activation frame range")?,
                token_count,
                sequence_count: 1,
                part_count: u32::try_from(expected_parts.len())
                    .context("activation part count exceeds u32")?,
                payload_bytes,
                frontier_identity: boundary.frontier_identity,
                parts,
            },
            payload: vec![0_u8; payload_len],
        })
    }

    /// Reserve the compute graphs serving will actually use before the first
    /// request pays for them. [`Self::warmup_generation_graph`] exercises a
    /// one-token single-sequence decode; the first real prefill and the first
    /// concurrent decode wave each need a larger graph, and the native
    /// runtime's lazy graph reservation charges that growth to the request
    /// that triggers it (a 314 ms `sched_reserve` on a GB10 spark for the
    /// first full ubatch). Warm both serving shapes at startup instead: one
    /// single-session prefill capped to the loaded batch limit, then one
    /// one-token decode wave within that limit. Best-effort: a model that cannot run the
    /// larger shapes still serves, keeping the lazy reservation.
    pub(crate) fn warmup_serving_shapes(&mut self, prefill_tokens: usize) -> Result<()> {
        if !self.can_warm_generation_graph() || prefill_tokens == 0 {
            return Ok(());
        }
        let token_id = self
            .model
            .tokenize("", true)?
            .into_iter()
            .next()
            .unwrap_or(0);
        self.warmup_prefill_shape(token_id, prefill_tokens);
        self.warmup_concurrent_decode_shape(token_id);
        Ok(())
    }

    fn warmup_prefill_shape(&mut self, token_id: i32, prefill_tokens: usize) {
        let Some(borrowed) = self.borrow_warmup_lane("serving prefill warmup") else {
            return;
        };
        let mut lane = borrowed.lane;
        let warmed = (|| {
            // The native context clamps configured limits during loading.
            let count = prefill_tokens.min(lane.session.batch_size()?);
            let input_frame = self.warmup_input_frame(count)?;
            let tokens = if input_frame.is_some() {
                vec![0; count]
            } else {
                vec![token_id; count]
            };
            let request = IterationBatchRequest {
                session: &mut lane.session,
                token_ids: &tokens,
                positions: &[],
                sampling: None,
                input: input_frame.as_ref(),
                // Real prefill chunks on a terminal stage sample their final
                // row: the graph reservation must cover the output head,
                // which a consumerless warmup iteration omits entirely.
                // Non-terminal stages only export their activation frontier.
                sample_last: self.is_terminal_warmup_stage(),
                phase: IterationBatchPhase::Prefill,
            };
            StageSession::iteration_batch_sampled(&mut [request]).map(|_| ())
        })();
        let result = warmed.and_then(|_| lane.session.reset());
        self.park_borrowed_lane(
            BorrowedLane {
                lane,
                from_pool: borrowed.from_pool,
            },
            result.is_ok(),
        );
        if let Err(error) = result {
            tracing::warn!(
                ?error,
                "serving prefill warmup failed; keeping lazy reservation"
            );
        }
    }

    fn warmup_concurrent_decode_shape(&mut self, token_id: i32) {
        let terminal = self.is_terminal_warmup_stage();
        let input_frame = match self.warmup_input_frame(1) {
            Ok(frame) => frame,
            Err(error) => {
                tracing::warn!(
                    ?error,
                    "serving decode-wave warmup could not build an input activation frame; keeping lazy reservation"
                );
                return;
            }
        };
        let token_ids = [if input_frame.is_some() { 0 } else { token_id }];
        let mut lanes = self.borrow_warmup_wave();
        if lanes.is_empty() {
            return;
        }
        let warmup_sampling = SamplingConfig {
            enabled: true,
            temperature: 0.0,
            ..SamplingConfig::default()
        };
        let mut requests = build_decode_warmup_requests(
            &mut lanes,
            &token_ids,
            input_frame.as_ref(),
            terminal,
            &warmup_sampling,
        );
        let warmed = StageSession::iteration_batch_sampled(&mut requests).map(|_| ());
        if let Err(error) = &warmed {
            tracing::warn!(
                ?error,
                "serving decode-wave warmup failed; keeping lazy reservation"
            );
        }
        self.retire_warmup_wave(lanes, warmed.is_ok());
        self.warmup_sampler_reservation(token_id, &warmup_sampling);
    }

    fn retire_warmup_wave(&mut self, lanes: Vec<(RuntimeLaneSession, bool)>, warmed: bool) {
        for (mut lane, from_pool) in lanes {
            // Only successfully warmed and reset borrowed lanes are reusable.
            let result = lane.session.reset();
            self.park_borrowed_lane(BorrowedLane { lane, from_pool }, warmed && result.is_ok());
            if let Err(error) = result {
                tracing::warn!(?error, "serving decode-wave warmup cleanup failed");
            }
        }
    }

    fn borrow_warmup_wave(&mut self) -> Vec<(RuntimeLaneSession, bool)> {
        let mut lanes = Vec::new();
        let mut wave_limit = self.lane_count as usize;
        while lanes.len() < wave_limit {
            let borrowed = match self.borrow_clean_lane() {
                Ok(Some(borrowed)) => borrowed,
                Ok(None) | Err(_) => break,
            };
            let lane = borrowed.lane;
            match lane.session.batch_size() {
                Ok(batch_size) => wave_limit = wave_limit.min(batch_size),
                Err(_) => {
                    self.park_borrowed_lane(
                        BorrowedLane {
                            lane,
                            from_pool: borrowed.from_pool,
                        },
                        false,
                    );
                    break;
                }
            }
            lanes.push((lane, borrowed.from_pool));
        }
        lanes
    }

    fn warmup_sampler_reservation(&mut self, token_id: i32, warmup_sampling: &SamplingConfig) {
        if !self.is_terminal_warmup_stage() {
            return;
        }
        // Converge the sampler-aware reservation: sampling attaches happen
        // after an iteration's decode, so the warmup so far can end with
        // the re-reserve armed (or never consumed) and the reservation
        // still sampler-less; the first request would then pay a
        // worst-case graph re-reserve. One decode with a sampler attached
        // guarantees the reservation is rebuilt sampler-aware (or confirmed
        // already covering) before traffic arrives.
        let Some(borrowed) = self.borrow_warmup_lane("sampler-aware warmup") else {
            return;
        };
        let mut lane = borrowed.lane;
        let staged = self.has_staged_activation_boundaries();
        let converged = if staged {
            (|| -> Result<()> {
                lane.session.configure_chat_sampling(
                    WARMUP_SAMPLING_METADATA,
                    0,
                    Some(warmup_sampling),
                )?;
                let input_frame = self.warmup_input_frame(1)?;
                let token_ids = [if input_frame.is_some() { 0 } else { token_id }];
                let request = IterationBatchRequest {
                    session: &mut lane.session,
                    token_ids: &token_ids,
                    positions: &[],
                    sampling: Some(warmup_sampling),
                    input: input_frame.as_ref(),
                    sample_last: true,
                    phase: IterationBatchPhase::Decode,
                };
                StageSession::iteration_batch_sampled(&mut [request])?;
                lane.session.reset()
            })()
        } else {
            lane.session
                .configure_chat_sampling(WARMUP_SAMPLING_METADATA, 0, Some(warmup_sampling))
                .and_then(|_| lane.session.decode_step(token_id))
                .and_then(|_| lane.session.reset())
        };
        self.park_borrowed_lane(
            BorrowedLane {
                lane,
                from_pool: borrowed.from_pool,
            },
            converged.is_ok(),
        );
        if let Err(error) = converged {
            tracing::warn!(
                ?error,
                "sampler-aware warmup failed; keeping lazy reservation"
            );
        }
    }

    fn borrow_warmup_lane(&mut self, phase: &str) -> Option<BorrowedLane> {
        match self.borrow_clean_lane() {
            Ok(Some(borrowed)) => Some(borrowed),
            Ok(None) => {
                tracing::warn!("{phase} could not borrow a lane: all execution lanes are busy");
                None
            }
            Err(error) => {
                tracing::warn!(?error, "{phase} could not borrow a lane");
                None
            }
        }
    }

    /// Takes an idle lane that kept no resident prefix, or a new one while a
    /// lane is free. `None` when every lane is busy. Never overwrite an idle
    /// session's retained prefix.
    fn borrow_clean_lane(&mut self) -> Result<Option<BorrowedLane>> {
        if let Some(index) = self
            .idle_sessions
            .iter()
            .position(|idle| idle.resident_prefix.is_none())
        {
            return Ok(Some(BorrowedLane {
                lane: self.idle_sessions.swap_remove(index),
                from_pool: true,
            }));
        }
        if !self.lane_is_free() {
            return Ok(None);
        }
        Ok(Some(BorrowedLane {
            lane: self.create_lane_session()?,
            from_pool: false,
        }))
    }

    /// Whether a lane is free for a new session: a discarded lane's index, or
    /// one never handed out.
    fn lane_is_free(&self) -> bool {
        !self.free_lane_indices.is_empty() || self.next_lane_index < self.lane_count as usize
    }

    /// Parks a borrowed lane that finished its job clean when the idle pool
    /// lent it. Any other lane is dropped, which frees it for the next session.
    fn park_borrowed_lane(&mut self, borrowed: BorrowedLane, clean: bool) {
        let BorrowedLane { lane, from_pool } = borrowed;
        if clean && from_pool {
            self.idle_sessions.push(lane);
        } else {
            // A failed decode or reset must not leave a dirty session reusable.
            let index = lane.index;
            drop(lane);
            self.free_lane_indices.push(index);
        }
    }

    /// Runs `work` on a clean lane and parks the lane again once it is reset.
    /// `None` when every lane is busy.
    pub(super) fn with_clean_lane<T>(
        &mut self,
        work: impl FnOnce(&mut StageSession) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        let Some(borrowed) = self.borrow_clean_lane()? else {
            return Ok(None);
        };
        let mut lane = borrowed.lane;
        let outcome = work(&mut lane.session);
        let clean = outcome.is_ok() && lane.session.reset().is_ok();
        self.park_borrowed_lane(
            BorrowedLane {
                lane,
                from_pool: borrowed.from_pool,
            },
            clean,
        );
        outcome
    }

    /// Runs `work` on a lane that holds a copy of resident prefix `cache_seq_id`.
    /// `None` when every lane is busy.
    pub(super) fn with_resident_prefix_copy<T>(
        &mut self,
        cache_seq_id: i32,
        token_ids: &[i32],
        work: impl FnOnce(&mut StageSession) -> Result<Option<T>>,
    ) -> Result<Option<T>> {
        self.with_clean_lane(|lane| {
            lane.restore_prefix(cache_seq_id, token_ids)?;
            work(lane)
        })
    }

    /// Release the session slot identified by `session_id`.
    ///
    /// This is the cleanup path called at the end of every chat
    /// completion (success, cancellation, or backend error). It must
    /// leave [`Self`] in a self-consistent state regardless of whether
    /// the underlying StageSession can be reset cleanly:
    ///
    ///  - The lane is either returned to `idle_sessions` (reset OK) or
    ///    dropped entirely (reset failed). Dropping the lane triggers
    ///    `StageSession::drop`, which calls `skippy_session_free` on
    ///    the C side — the authoritative path for releasing native KV
    ///    cells held by that sequence id.
    ///  - `session_token_counts` and `session_resident_prefixes` for
    ///    `session_id` are always removed.
    ///  - The function always returns `Ok` so per-request cleanup at
    ///    callsites never propagates a reset failure as a request
    ///    error. The outcome is reported via [`RuntimeSessionDropStats`]
    ///    fields (`lane_discarded`, `lane_discard_reason`) for
    ///    telemetry.
    ///
    /// Previously a reset error propagated `?` through this function,
    /// which left `session_token_counts` holding stale entries and dropped the lane on the floor without
    /// any record. That accumulated bookkeeping drift over time and
    /// could leave the native KV cache reporting "all slots in use"
    /// long after the owning sessions were gone, producing
    /// `failed to find a memory slot` errors on subsequent admissions.
    pub fn drop_session_timed(&mut self, session_id: &str) -> Result<RuntimeSessionDropStats> {
        self.abandon_session_end_kv_exports(session_id);
        self.forget_reset_session(session_id);
        // A draft owed after an early verdict dies with its session, including
        // when the connection failed before the draft was sent.
        self.dflash_deferred_drafts.remove(session_id);
        let reset_started = Instant::now();
        let mut reset_session = false;
        let preserved_resident_prefix = false;
        let mut lane_discarded = false;
        let mut lane_discard_reason: Option<String> = None;

        if let Some(mut lane_session) = self.sessions.remove(session_id) {
            self.cells_freed_at.get_or_insert_with(Instant::now);
            let lane_index = lane_session.index;
            // Always release the lane's native KV cells back to the
            // unified pool. The trim+preserve path kept the lane's cells
            // pinned to a specific (`page_id`, `token_count`) pair so a
            // future request whose content prefix hashed to the *exact*
            // same `page_id` AND same `token_count` could acquire the
            // warm lane via `acquire_resident_prefix_lane`. Real chat /
            // agent workloads vary the conversation tail every turn, so
            // both the hash and the length change request-to-request and
            // that exact-match acquisition almost never fires. Meanwhile
            // the pinned cells remain claimed in the unified pool, in
            // parallel with the cells the cache layer itself pins, and
            // the pool runs out of contiguous space — producing
            // `decode: failed to find a memory slot` under repeated
            // tool-using agent traffic. Cross-request prefix
            // reuse is still done by the cache layer (by `page_id`); we
            // just stop double-claiming cells on the lane side.
            self.session_resident_prefixes.remove(session_id);
            reset_session = true;
            let idle_pool_full = self
                .max_idle_sessions
                .is_some_and(|max| self.idle_sessions.len() >= max);
            match lane_session.session.reset() {
                Ok(()) if idle_pool_full => {
                    // The idle pool is already at model_fit.cache_idle_slots
                    // capacity: drop this lane (releasing its native KV
                    // cells via StageSession::drop) instead of growing the
                    // pool past the configured bound.
                    drop(lane_session);
                    self.free_lane_indices.push(lane_index);
                }
                Ok(()) => {
                    lane_session.resident_prefix = None;
                    self.idle_sessions.push(lane_session);
                }
                Err(reset_err) => {
                    lane_discarded = true;
                    let reason = format!("reset() failed ({reset_err:#})");
                    let _ = skippy_events::diagnostics::emit(
                        skippy_events::diagnostics::ServingDiagnostic::Warning {
                            message: "Discarding Skippy runtime lane after reset failure"
                                .to_string(),
                            context: Some(format!(
                                "lane_index={lane_index} session_id={session_id} reason={reason}"
                            )),
                        },
                    );
                    lane_discard_reason = Some(reason);
                    drop(lane_session);
                    self.free_lane_indices.push(lane_index);
                }
            }
        }

        // Always clear per-session bookkeeping. The previous version
        // skipped these when reset returned Err, which leaked entries.
        //
        // session_resident_prefixes is also cleared here defensively:
        // it's already removed above on the active-session path, but
        // calling drop_session_timed for an id that's no longer in
        // `sessions` (idempotent cleanup, stale callers) must still
        // clear any stray resident-prefix entry under that id.
        self.session_token_counts.remove(session_id);
        self.session_resident_prefixes.remove(session_id);
        self.release_receipt_turn(session_id);

        let reset_ms = reset_started.elapsed().as_secs_f64() * 1000.0;
        // The real decision this function already made: a reset() failure
        // discards the lane (its capacity is reclaimed via
        // `free_lane_indices` rather than returned to the idle pool) --
        // that IS the "session abandoned/reclaimed" transition. A clean
        // reset (with or without also hitting a full idle pool) is the
        // "session reset" transition. Only one of the two ever applies per
        // call, matching the mutually exclusive branches above.
        if lane_discarded {
            self.notify_session_lifecycle(
                super::lifecycle::SessionLifecycleEvent::SessionReclaimed,
            );
        } else if reset_session {
            self.notify_session_lifecycle(super::lifecycle::SessionLifecycleEvent::SessionReset {
                reset_ms,
            });
        }

        Ok(RuntimeSessionDropStats {
            reset_session,
            reset_ms,
            preserved_resident_prefix,
            lane_discarded,
            lane_discard_reason,
            stats_after: self.session_stats(),
        })
    }

    pub fn session_stats(&self) -> RuntimeSessionStats {
        let mut max_session_tokens = 0u64;
        let mut total_session_tokens = 0u64;
        // Graph reuse is the single biggest lever on split decode throughput
        // and is invisible to the host without this counter: llama counts it,
        // but the count stops at the C++ boundary, so the hit rate can only be
        // inferred from throughput deltas between builds.
        let mut graphs_reused = 0u64;
        let mut tokens_evaluated = 0u64;
        let mut lanes = (0..self.lane_count as usize)
            .map(|index| RuntimeSessionLaneStats {
                index,
                active: false,
                session_id: None,
                token_count: None,
            })
            .collect::<Vec<_>>();

        for (session_id, lane_session) in &self.sessions {
            if let Some(stats) = lane_session.session.graph_reuse_stats() {
                graphs_reused = graphs_reused.saturating_add(stats.graphs_reused);
                tokens_evaluated = tokens_evaluated.saturating_add(stats.tokens_evaluated);
            }
            if let Some(token_count) = self.session_token_counts.get(session_id).copied() {
                max_session_tokens = max_session_tokens.max(token_count);
                total_session_tokens = total_session_tokens.saturating_add(token_count);
            }
            if let Some(lane) = lanes.get_mut(lane_session.index) {
                lane.active = true;
                lane.session_id = Some(session_id.clone());
                lane.token_count = self.session_token_counts.get(session_id).copied();
            }
        }

        RuntimeSessionStats {
            lane_count: self.lane_count as usize,
            active_sessions: self.sessions.len(),
            idle_sessions: self.idle_sessions.len(),
            idle_resident_prefixes: self
                .idle_sessions
                .iter()
                .filter(|idle| idle.resident_prefix.is_some())
                .count(),
            tracked_token_counts: self.session_token_counts.len(),
            max_session_tokens,
            total_session_tokens,
            graphs_reused,
            tokens_evaluated,
            lanes,
        }
    }

    pub(super) fn take_idle_session(&mut self) -> Option<RuntimeLaneSession> {
        if let Some(index) = self
            .idle_sessions
            .iter()
            .position(|idle| idle.resident_prefix.is_none())
        {
            return Some(self.idle_sessions.swap_remove(index));
        }
        self.idle_sessions.pop()
    }

    pub fn retain_resident_prefix_on_drop(
        &mut self,
        session_id: &str,
        page_id: String,
        token_count: u64,
    ) -> Result<()> {
        if !self.sessions.contains_key(session_id) {
            bail!("session {session_id} does not exist");
        }
        if self
            .session_resident_prefixes
            .get(session_id)
            .is_some_and(|current| current.token_count >= token_count)
        {
            return Ok(());
        }
        self.session_resident_prefixes.insert(
            session_id.to_string(),
            ResidentLanePrefix {
                page_id,
                token_count,
            },
        );
        Ok(())
    }

    pub fn acquire_resident_prefix_lane(
        &mut self,
        session_id: &str,
        page_id: &str,
        token_count: u64,
    ) -> Result<bool> {
        self.complete_parked_session_ends();
        if self.sessions.contains_key(session_id) {
            bail!("session {session_id} already exists");
        }
        self.ensure_not_reset_by_panic(session_id)?;
        let Some(index) = self.idle_sessions.iter().position(|idle| {
            idle.resident_prefix.as_ref().is_some_and(|prefix| {
                prefix.page_id == page_id && prefix.token_count == token_count
            })
        }) else {
            return Ok(false);
        };
        let mut idle = self.idle_sessions.swap_remove(index);
        idle.resident_prefix = None;
        self.abandon_session_end_kv_exports(session_id);
        self.sessions.insert(session_id.to_string(), idle);
        self.note_receipt_sequence(session_id);
        self.session_token_counts
            .insert(session_id.to_string(), token_count);
        self.session_resident_prefixes.insert(
            session_id.to_string(),
            ResidentLanePrefix {
                page_id: page_id.to_string(),
                token_count,
            },
        );
        Ok(true)
    }

    pub fn has_session_range(&self, session_id: &str, token_start: u64, token_count: u64) -> bool {
        let Some(token_end) = token_start.checked_add(token_count) else {
            return false;
        };
        self.session_token_counts
            .get(session_id)
            .copied()
            .is_some_and(|known_tokens| token_end <= known_tokens)
    }

    pub fn export_kv_page(
        &mut self,
        session_id: &str,
        token_start: u64,
        token_count: u64,
    ) -> Result<RuntimeKvPage> {
        self.validate_export_range(session_id, token_start, token_count)?;
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        let session = self.session(session_id)?;
        session.export_kv_page(layer_start, layer_end, token_start, token_count)
    }

    /// Bytes [`Self::export_kv_page`] would allocate, without copying state.
    pub fn kv_page_size(
        &mut self,
        session_id: &str,
        token_start: u64,
        token_count: u64,
    ) -> Result<u64> {
        self.validate_export_range(session_id, token_start, token_count)?;
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        self.session(session_id)?
            .kv_page_size(layer_start, layer_end, token_start, token_count)
    }

    /// The layout [`Self::export_kv_page`] would describe, without copying.
    pub fn kv_page_layout(
        &mut self,
        session_id: &str,
        token_start: u64,
        token_count: u64,
    ) -> Result<RuntimeKvPageDesc> {
        self.validate_export_range(session_id, token_start, token_count)?;
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        self.session(session_id)?
            .kv_page_layout(layer_start, layer_end, token_start, token_count)
    }

    pub fn probe_kv_page(
        &mut self,
        session_id: &str,
        token_start: u64,
        token_count: u64,
    ) -> Result<RuntimeKvPageDesc> {
        self.validate_export_range(session_id, token_start, token_count)?;
        let layer_start = i32::try_from(self.model_layer_start())?;
        let layer_end = i32::try_from(self.model_layer_end())?;
        let session = self.session(session_id)?;
        let page = session.export_kv_page(layer_start, layer_end, token_start, token_count)?;
        Ok(page.desc)
    }

    pub fn import_kv_page(
        &mut self,
        session_id: &str,
        desc: &RuntimeKvPageDesc,
        bytes: &[u8],
    ) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        let session = self.session(session_id)?;
        session.import_kv_page(desc, bytes)?;
        let token_end = desc
            .token_start
            .checked_add(desc.token_count)
            .ok_or_else(|| anyhow::anyhow!("KV page token range overflows"))?;
        self.session_token_counts
            .entry(session_id.to_string())
            .and_modify(|current| *current = (*current).max(token_end))
            .or_insert(token_end);
        Ok(())
    }

    pub fn import_cachegen_kv_page(
        &mut self,
        session_id: &str,
        desc: &RuntimeKvPageDesc,
        archive: &[u8],
    ) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        let session = self.session(session_id)?;
        session.import_cachegen_kv_page(desc, archive)?;
        let token_end = desc
            .token_start
            .checked_add(desc.token_count)
            .ok_or_else(|| anyhow::anyhow!("CacheGen KV page token range overflows"))?;
        self.session_token_counts
            .entry(session_id.to_string())
            .and_modify(|current| *current = (*current).max(token_end))
            .or_insert(token_end);
        Ok(())
    }

    pub fn resident_prefix_bytes(&mut self, session_id: &str, cache_seq_id: i32) -> Result<u64> {
        self.session(session_id)?
            .resident_prefix_bytes(cache_seq_id)
    }

    pub fn save_resident_prefix(
        &mut self,
        session_id: &str,
        cache_seq_id: i32,
        token_count: u64,
    ) -> Result<()> {
        self.session(session_id)?
            .save_prefix(cache_seq_id, token_count)
    }

    pub fn restore_resident_prefix(
        &mut self,
        session_id: &str,
        cache_seq_id: i32,
        token_ids: &[i32],
    ) -> Result<()> {
        self.abandon_session_end_kv_exports(session_id);
        let session = self.session(session_id)?;
        session.restore_prefix(cache_seq_id, token_ids)?;
        session.restore_token_history(token_ids)?;
        self.session_token_counts
            .insert(session_id.to_string(), token_ids.len() as u64);
        Ok(())
    }

    pub fn borrow_resident_prefix_session(
        &mut self,
        session_id: &str,
        cache_seq_id: i32,
        token_ids: &[i32],
    ) -> Result<()> {
        self.complete_parked_session_ends();
        if self.sessions.contains_key(session_id) {
            bail!("session {session_id} already exists");
        }
        self.ensure_not_reset_by_panic(session_id)?;
        let model = &self.model;
        let (index, session) = create_indexed_lane_resource(
            &mut self.next_lane_index,
            &mut self.free_lane_indices,
            self.lane_count,
            || model.create_session_from_resident_prefix(cache_seq_id, token_ids),
        )?;
        let lane_session = RuntimeLaneSession {
            index,
            session,
            resident_prefix: None,
        };
        self.abandon_session_end_kv_exports(session_id);
        self.sessions.insert(session_id.to_string(), lane_session);
        self.session_token_counts
            .insert(session_id.to_string(), token_ids.len() as u64);
        self.note_receipt_sequence(session_id);
        Ok(())
    }

    pub fn drop_resident_prefix_sequence(
        &mut self,
        session_id: &str,
        cache_seq_id: i32,
    ) -> Result<()> {
        self.cells_freed_at.get_or_insert_with(Instant::now);
        self.active_session(session_id)?.drop_sequence(cache_seq_id)
    }

    /// Overwrite what ended sessions and dropped prefixes left behind; `None`
    /// when the engine cannot. While a session runs its working buffers stay,
    /// and `cells_freed_at` starts over so that a later call gets them.
    pub(crate) fn wipe_unused_state(&mut self) -> Option<u64> {
        let idle = self.sessions.is_empty();
        self.cells_freed_at = (!idle).then(Instant::now);
        #[cfg(test)]
        if self.modelless_for_test {
            return Some(0);
        }
        // SAFETY: `&mut self` holds the runtime lock every use of the model
        // takes, and `idle` says whether a session is active.
        unsafe { self.model.wipe_unused_state(idle) }
    }

    pub fn memory_used_cells(&mut self, session_id: &str) -> Result<u64> {
        self.active_session(session_id)?.memory_used_cells()
    }

    pub(super) fn add_session_tokens(&mut self, session_id: &str, count: u64) {
        self.session_token_counts
            .entry(session_id.to_string())
            .and_modify(|current| *current = current.saturating_add(count))
            .or_insert(count);
    }

    fn validate_export_range(
        &self,
        session_id: &str,
        token_start: u64,
        token_count: u64,
    ) -> Result<()> {
        let token_end = token_start
            .checked_add(token_count)
            .ok_or_else(|| anyhow::anyhow!("KV page token range overflows"))?;
        let known_tokens = self
            .session_token_counts
            .get(session_id)
            .copied()
            .unwrap_or_default();
        if token_end > known_tokens {
            bail!(
                "cannot export KV page [{token_start}, {token_end}) from session with {known_tokens} known tokens"
            );
        }
        Ok(())
    }

    pub(super) fn model_layer_start(&self) -> u32 {
        self.layer_start
    }

    pub(super) fn model_layer_end(&self) -> u32 {
        self.layer_end
    }

    pub(super) fn create_lane_session(&mut self) -> Result<RuntimeLaneSession> {
        let model = &self.model;
        let (index, session) = create_indexed_lane_resource(
            &mut self.next_lane_index,
            &mut self.free_lane_indices,
            self.lane_count,
            || model.create_session(),
        )?;
        Ok(RuntimeLaneSession {
            index,
            session,
            resident_prefix: None,
        })
    }
}

/// Check whether loaded capabilities and stage placement can serve System One.
fn system_one_endpoint_is_runnable(
    has_canvas: bool,
    has_causal_readout: bool,
    has_input_boundary: bool,
    has_output_boundary: bool,
    lane_count: u32,
) -> bool {
    !has_input_boundary
        && lane_count > 0
        && (has_causal_readout || (has_canvas && !has_output_boundary && lane_count == 1))
}

/// Clamps a requested idle-pool prewarm target to `model_fit.cache_idle_slots`
/// (`max_idle_sessions`). `None` preserves today's behavior: the target is
/// bounded only by `lane_count` in [`RuntimeState::prewarm_idle_sessions`].
pub(super) fn capped_target_idle_sessions(
    target_idle_sessions: usize,
    max_idle_sessions: Option<usize>,
) -> usize {
    match max_idle_sessions {
        Some(max) => target_idle_sessions.min(max),
        None => target_idle_sessions,
    }
}

/// Allocate the next lane slot.
///
/// Prefers indices in `free_lane_indices` (lanes previously discarded
/// via [`RuntimeState::drop_session_timed`]) so they can be reused
/// without growing `next_lane_index` past `lane_count`. If the free
/// list is empty, falls through to bumping `next_lane_index`. If both
/// are exhausted, returns "all execution lanes are busy".
///
/// If `create()` fails after popping from the free list, the index is
/// pushed back so a retry can reuse it. The high-water counter is only
/// bumped on success, matching the prior behavior.
pub(super) fn create_indexed_lane_resource<T>(
    next_lane_index: &mut usize,
    free_lane_indices: &mut Vec<usize>,
    lane_count: u32,
    create: impl FnOnce() -> Result<T>,
) -> Result<(usize, T)> {
    if let Some(index) = free_lane_indices.pop() {
        let resource = match create() {
            Ok(resource) => resource,
            Err(err) => {
                // Return the freed index so the next allocation can
                // still reuse it.
                free_lane_indices.push(index);
                return Err(err);
            }
        };
        return Ok((index, resource));
    }
    if *next_lane_index >= lane_count as usize {
        bail!("all execution lanes are busy");
    }
    let index = *next_lane_index;
    let resource = create()?;
    *next_lane_index = index + 1;
    Ok((index, resource))
}

#[cfg(test)]
#[path = "lane_lifecycle/tests.rs"]
mod tests;
