//! Stands in for ONNX serving in a build without the `onnx` feature.

use std::{convert::Infallible, path::Path};

use anyhow::{Result, bail, ensure};

use crate::cli::{ServeCommandArgs, ServeOpenAiArgs};

pub(crate) fn is_bundle(_path: &Path) -> bool {
    false
}

pub(crate) fn bundle(args: &ServeOpenAiArgs) -> Result<Option<Infallible>> {
    ensure!(
        args.model_path
            .as_deref()
            .and_then(Path::extension)
            .is_none_or(|extension| extension != "onnx"),
        "this build of skippy cannot serve ONNX models"
    );
    Ok(None)
}

pub(crate) async fn serve(_args: ServeCommandArgs) -> Result<()> {
    bail!("this build of skippy cannot serve ONNX models")
}
