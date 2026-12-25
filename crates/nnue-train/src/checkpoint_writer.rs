//! Writes checkpoint files on a background thread while training continues.

use std::io;
use std::path::Path;
use std::thread::JoinHandle;

use crate::trainer::OutputFormat;

/// The training state of one superbatch, ready to be written to checkpoint files.
pub trait CheckpointSource {
    /// Writes the quantised inference file.
    fn save_checkpoint(
        &mut self,
        path: &Path,
        fv_scale: Option<i32>,
        output_format: OutputFormat,
    ) -> io::Result<()>;

    /// Writes the raw checkpoint used by `--resume`.
    fn save_resume_checkpoint(&mut self, path: &Path) -> io::Result<()>;
}

/// Runs at most one checkpoint write at a time. Dropping it waits for that write, so a run that
/// stops early still completes the files of its last save.
#[derive(Default)]
pub(crate) struct CheckpointWriter {
    running: Option<(JoinHandle<io::Result<()>>, Vec<String>)>,
}

impl CheckpointWriter {
    /// Starts `write`, which creates `files`, after the previous write has been waited for.
    pub(crate) fn start(
        &mut self,
        files: Vec<String>,
        write: impl FnOnce() -> io::Result<()> + Send + 'static,
    ) -> io::Result<()> {
        assert!(self.running.is_none(), "the previous write was waited for");
        let thread = std::thread::Builder::new()
            .name("checkpoint-writer".into())
            .spawn(write)?;
        self.running = Some((thread, files));
        Ok(())
    }

    /// The files of a write that has ended since the last call, without waiting for a running one.
    pub(crate) fn poll(&mut self) -> io::Result<Vec<String>> {
        match &self.running {
            Some((thread, _)) if thread.is_finished() => self.wait(),
            _ => Ok(Vec::new()),
        }
    }

    /// Waits for the running write and returns the files it wrote.
    pub(crate) fn wait(&mut self) -> io::Result<Vec<String>> {
        let Some((thread, files)) = self.running.take() else {
            return Ok(Vec::new());
        };
        thread
            .join()
            .map_err(|_| io::Error::other("the checkpoint writer thread panicked"))??;
        Ok(files)
    }
}

impl Drop for CheckpointWriter {
    fn drop(&mut self) {
        if let Err(error) = self.wait() {
            eprintln!("[train] error: failed to write a checkpoint: {error}");
        }
    }
}
