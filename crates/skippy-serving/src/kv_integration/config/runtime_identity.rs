//! Construct cache tiers from the loaded runtime's admitted capabilities.
use super::*;

impl KvStageIntegration {
    /// Combine loaded cache capabilities with the model identity admitted by serving.
    pub fn from_runtime_with_l3_manager(
        config: &StageConfig,
        runtime: &Arc<Mutex<crate::runtime_state::RuntimeState>>,
        manager: Option<L3CacheManager>,
        observer: Option<Arc<dyn KvLifecycleObserver>>,
    ) -> Result<Option<Self>> {
        let (kind, memory) = {
            let runtime = crate::runtime_state::panic_recovery::lock_runtime(runtime);
            let capability = runtime.model.capability();
            (
                capability.as_ref().map(|value| value.state_kind),
                capability.as_ref().map(|value| value.cache_capabilities),
            )
        };
        let forgets = config
            .kv_cache
            .as_ref()
            .is_some_and(|cache| cache.idle_limit_secs.is_some());
        anyhow::ensure!(
            !(forgets && manager.is_some()),
            "prefix-cache-idle-secs cannot forget what kv-cache-disk writes; turn one of them off"
        );
        let integration =
            Self::from_loaded_model_with_l3_manager(config, kind, memory, manager, observer)?;
        if let Some(kept) = integration.as_ref().filter(|kept| kept.idle.is_some()) {
            let wipes = kept.records_resident_prefixes()
                && !kept.resident_requires_checkpoint()
                && crate::runtime_state::panic_recovery::lock_runtime(runtime)
                    .wipe_unused_state()
                    .is_some();
            if !wipes {
                emit_cache_disabled_warning(
                    config,
                    "this model's kept state cannot be overwritten, which prefix-cache-idle-secs needs",
                );
                return Ok(None);
            }
            crate::zeroing_allocator::zero_freed_memory();
        }
        if let Some(max_bytes) = integration
            .as_ref()
            .and_then(Self::resident_checkpoint_reservation)
        {
            crate::runtime_state::panic_recovery::lock_runtime(runtime)
                .model
                .reserve_resident_checkpoints(max_bytes)?;
        }
        Ok(integration)
    }
}
