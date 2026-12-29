//! A GPU backend chosen by name must have a GPU to run on.
//!
//! A backend whose driver does not start offers no device, and the engine then
//! places every layer on the CPU. That suits a runtime Skippy picked itself. A
//! user who names a GPU backend has sized the model for that GPU instead.

use anyhow::{Result, bail};
use skippy_api::native_runtime::NativeRuntimeOptions;
use skippy_protocol::StageConfig;
use skippy_runtime::{BackendDevice, BackendDeviceType};
use skippy_runtime_install::{NativeRuntimeFlavor, RuntimeSelection};

/// The GPU backend named with `--runtime-selection`, if one was.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChosenGpuBackend(Option<NativeRuntimeFlavor>);

impl ChosenGpuBackend {
    pub(crate) fn from_options(options: &NativeRuntimeOptions) -> Result<Self> {
        // A statically linked engine takes no selection.
        if cfg!(not(feature = "dynamic-native-runtime")) {
            return Ok(Self(None));
        }
        Ok(Self(
            match RuntimeSelection::parse(options.selection.as_deref())? {
                RuntimeSelection::Backend { kind, .. } if kind != NativeRuntimeFlavor::Cpu => {
                    Some(kind)
                }
                _ => None,
            },
        ))
    }

    /// Fails if `config` puts layers on a GPU and the chosen backend has none.
    /// The native runtime must be loaded.
    pub(crate) fn require_device(&self, config: &StageConfig) -> Result<()> {
        if self.0.is_none() || !wants_gpu(config) {
            return Ok(());
        }
        self.require_one_of(&skippy_runtime::backend_devices()?)
    }

    fn require_one_of(&self, devices: &[BackendDevice]) -> Result<()> {
        let Some(kind) = &self.0 else { return Ok(()) };
        if devices.iter().any(|device| {
            matches!(
                device.device_type,
                BackendDeviceType::Gpu | BackendDeviceType::IntegratedGpu
            )
        }) {
            return Ok(());
        }
        bail!(
            "no usable GPU for the {kind} runtime: its driver did not start or offers no device; \
             use --runtime-selection cpu or --n-gpu-layers 0 to serve on the CPU"
        )
    }
}

/// A device named in the config is checked when the model is opened.
fn wants_gpu(config: &StageConfig) -> bool {
    config.n_gpu_layers != 0 && config.selected_device.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(device_type: BackendDeviceType) -> BackendDevice {
        BackendDevice {
            name: "device".to_string(),
            description: None,
            device_id: None,
            memory_free: 0,
            memory_total: 0,
            device_type,
            caps: 0,
        }
    }

    #[test]
    fn a_chosen_gpu_backend_needs_a_gpu() {
        let chosen = ChosenGpuBackend(Some(NativeRuntimeFlavor::Vulkan));
        let cpu = device(BackendDeviceType::Cpu);
        let error = chosen
            .require_one_of(std::slice::from_ref(&cpu))
            .unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("no usable GPU for the vulkan runtime"),
            "{error}"
        );
        assert!(chosen.require_one_of(&[]).is_err());
        for gpu in [BackendDeviceType::Gpu, BackendDeviceType::IntegratedGpu] {
            chosen.require_one_of(&[cpu.clone(), device(gpu)]).unwrap();
        }
    }

    #[cfg(feature = "dynamic-native-runtime")]
    #[test]
    fn only_a_gpu_backend_chosen_by_name_counts() {
        for (selection, chosen) in [
            (None, false),
            (Some("recommended"), false),
            (Some("cpu"), false),
            (Some("vulkan"), true),
            (Some("cuda12"), true),
        ] {
            let options = NativeRuntimeOptions {
                selection: selection.map(str::to_string),
                ..NativeRuntimeOptions::default()
            };
            let backend = ChosenGpuBackend::from_options(&options).unwrap();
            assert_eq!(backend.0.is_some(), chosen, "{selection:?}");
        }
    }

    #[test]
    fn a_config_that_stays_on_the_cpu_needs_no_gpu() {
        for (n_gpu_layers, wants) in [(-1, true), (12, true), (0, false)] {
            let config = StageConfig {
                n_gpu_layers,
                ..StageConfig::default()
            };
            assert_eq!(wants_gpu(&config), wants, "{n_gpu_layers}");
        }
    }
}
