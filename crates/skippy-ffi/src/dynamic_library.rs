use libloading::Library;
use std::error::Error;
use std::io;
use std::path::Path;

fn format_load_error(path: &Path, error: &libloading::Error) -> String {
    let os_error = error
        .source()
        .and_then(|source| source.downcast_ref::<io::Error>());
    match os_error {
        Some(os_error) => format!(
            "failed to load native runtime library {}: {} (OS error {}: {})",
            path.display(),
            error,
            os_error.raw_os_error().unwrap_or(0),
            os_error,
        ),
        None => format!(
            "failed to load native runtime library {}: {} (OS error {})",
            path.display(),
            error,
            source_less_os_error_label(error),
        ),
    }
}

fn source_less_os_error_label(error: &libloading::Error) -> &'static str {
    #[cfg(target_os = "windows")]
    {
        if matches!(error, libloading::Error::LoadLibraryExWUnknown) {
            "0"
        } else {
            "unavailable"
        }
    }

    #[cfg(not(target_os = "windows"))]
    {
        let _ = error;
        "unavailable"
    }
}

#[cfg(target_os = "windows")]
pub(crate) unsafe fn load(path: &Path) -> Result<Library, String> {
    use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library as WindowsLibrary};

    // LoadLibraryExW normally searches the application directory for a
    // dependent DLL, even when the requested DLL has an absolute path. Native
    // runtimes are installed elsewhere, so make the loaded DLL's directory the
    // first dependency search location.
    // Native runtime manifests declare their libraries with POSIX separators
    // and Path::join keeps them, so runtime library paths reach this point
    // with a mixed-separator tail (`...\lib/llama.dll`). LoadLibraryExW fails
    // those with ERROR_MOD_NOT_FOUND even though the file exists, and
    // LOAD_WITH_ALTERED_SEARCH_PATH cannot derive the dependency directory
    // from them. Rebuilding the path from its components normalizes every
    // separator to a backslash.
    let normalized: std::path::PathBuf = path.components().collect();
    let result =
        unsafe { WindowsLibrary::load_with_flags(&normalized, LOAD_WITH_ALTERED_SEARCH_PATH) };
    result
        .map(Into::into)
        .map_err(|error| format_load_error(path, &error))
}

#[cfg(not(target_os = "windows"))]
pub(crate) unsafe fn load(path: &Path) -> Result<Library, String> {
    let selected = for_processor(path, supports_x86_64_v3());
    let path = selected.as_deref().unwrap_or(path);
    unsafe { Library::new(path) }.map_err(|error| format_load_error(path, &error))
}

/// The copy of `path` built for newer x86 processors, when the runtime has one
/// and this processor can run it. ld.so chooses the same way for dependencies,
/// but not for a library opened by path; choosing differently would load both.
#[cfg(not(target_os = "windows"))]
fn for_processor(path: &Path, x86_64_v3: bool) -> Option<std::path::PathBuf> {
    if !x86_64_v3 {
        return None;
    }
    let newer = path
        .parent()?
        .join("glibc-hwcaps/x86-64-v3")
        .join(path.file_name()?);
    newer.is_file().then_some(newer)
}

/// Every feature of the x86-64-v3 level beyond v2.
#[cfg(all(not(target_os = "windows"), target_arch = "x86_64"))]
fn supports_x86_64_v3() -> bool {
    use std::arch::is_x86_feature_detected as has;
    has!("avx2")
        && has!("bmi1")
        && has!("bmi2")
        && has!("f16c")
        && has!("fma")
        && has!("lzcnt")
        && has!("movbe")
}

#[cfg(all(not(target_os = "windows"), not(target_arch = "x86_64")))]
fn supports_x86_64_v3() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::format_load_error;
    use libloading::Library;
    use std::path::Path;

    #[test]
    fn load_error_includes_library_path_and_os_error() {
        let path = Path::new("skippy-missing-native-runtime.dll");
        let expected_error = match unsafe { Library::new(path) } {
            Ok(_) => panic!("unexpectedly loaded missing test library"),
            Err(error) => error,
        };

        let message =
            unsafe { super::load(path) }.expect_err("unexpectedly loaded missing test library");
        assert!(message.contains(path.to_string_lossy().as_ref()));
        assert!(message.contains("OS error"));
        assert!(message.contains(&expected_error.to_string()));

        if let Some(os_error) = std::error::Error::source(&expected_error)
            .and_then(|source| source.downcast_ref::<std::io::Error>())
            && let Some(code) = os_error.raw_os_error()
        {
            assert!(message.contains(&format!("OS error {code}")));
        }
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn newer_processors_get_their_own_copy_when_there_is_one() {
        let dir = std::env::temp_dir().join(format!("skippy-ffi-hwcaps-{}", std::process::id()));
        let newer = dir.join("glibc-hwcaps/x86-64-v3");
        std::fs::create_dir_all(&newer).unwrap();
        std::fs::write(newer.join("libggml-cpu.so.1"), b"").unwrap();

        let cpu = dir.join("libggml-cpu.so.1");
        assert_eq!(
            super::for_processor(&cpu, true),
            Some(newer.join("libggml-cpu.so.1"))
        );
        assert_eq!(super::for_processor(&cpu, false), None);
        assert_eq!(super::for_processor(&dir.join("libggml.so.1"), true), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn source_less_non_windows_errors_report_unavailable_os_error() {
        let path = Path::new("skippy-missing-native-runtime.dll");
        let message = format_load_error(path, &libloading::Error::DlOpenUnknown);

        assert!(message.contains("OS error unavailable"));
        assert!(!message.contains("OS error 0"));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn component_collection_normalizes_posix_separators() {
        // The windows load() relies on this: a manifest-derived path with a
        // POSIX tail must come out with backslashes only, or LoadLibraryExW
        // rejects it with ERROR_MOD_NOT_FOUND.
        let mixed = Path::new(r"C:\runtime\lib/llama.dll");
        let normalized: std::path::PathBuf = mixed.components().collect();
        assert_eq!(normalized, Path::new(r"C:\runtime\lib\llama.dll"));
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn unknown_windows_errors_report_os_error_zero() {
        let path = Path::new("skippy-missing-native-runtime.dll");
        let message = format_load_error(path, &libloading::Error::LoadLibraryExWUnknown);

        assert!(message.contains("OS error 0"));
    }
}
