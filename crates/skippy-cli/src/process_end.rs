//! Ends the process once the application has shut down.

/// Ends the process with `code`, without running the exit handlers of the
/// loaded libraries on Linux.
///
/// NVIDIA's Vulkan driver optimizes shaders on a thread of its own, which it
/// does not stop before its exit handler unloads the library that thread
/// runs. A process that returned from `main` then sometimes ended with
/// SIGSEGV or SIGABRT in place of its exit code. Nothing here depends on an
/// exit handler: the models are freed and the runtime is shut down, and the
/// buffered output is written below.
#[cfg(target_os = "linux")]
pub fn end_process(code: u8) -> std::process::ExitCode {
    use std::io::Write;

    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: `fflush(NULL)` writes out every open C stream, and `_exit` ends
    // the process without returning. Neither touches memory of this program.
    unsafe {
        libc::fflush(std::ptr::null_mut());
        libc::_exit(i32::from(code))
    }
}

#[cfg(not(target_os = "linux"))]
pub fn end_process(code: u8) -> std::process::ExitCode {
    code.into()
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::process::{Command, Stdio};

    const CHILD: &str = "SKIPPY_TEST_END_PROCESS";

    extern "C" fn crash() {
        std::process::abort();
    }

    /// The child of the test below; does nothing in a normal test run.
    #[test]
    fn child_with_a_crashing_exit_handler() {
        if std::env::var_os(CHILD).is_none() {
            return;
        }
        // SAFETY: the handler is a plain function, and the format string and
        // its C stream are valid for the call.
        unsafe {
            assert_eq!(libc::atexit(crash), 0);
            libc::printf(c"buffered by C\n".as_ptr());
        }
        print!("buffered by Rust");
        let _ = super::end_process(3);
    }

    #[test]
    fn keeps_the_exit_code_and_the_output_when_an_exit_handler_crashes() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "--nocapture",
                "process_end::tests::child_with_a_crashing_exit_handler",
            ])
            .env(CHILD, "1")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert_eq!(output.status.code(), Some(3), "{:?}", output.status);
        assert!(stdout.contains("buffered by C"), "{stdout}");
        assert!(stdout.contains("buffered by Rust"), "{stdout}");
    }
}
