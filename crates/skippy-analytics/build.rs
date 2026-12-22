fn main() {
    // `option_env!` is resolved at compile time, so without this the crate
    // would not rebuild when the release pipeline sets or changes it, and a
    // stale object would ship with the wrong version.
    println!("cargo:rerun-if-env-changed=SKIPPY_BUILD_VERSION");
}
