//! Writing a file through a temporary renamed into place.

use crate::error::{Error, Result};
use std::fs::{File, OpenOptions};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

/// Write the file at `path` with `write`, through a temporary beside it that
/// is renamed into place once it is complete: a failure part-way leaves the
/// file as it was.
///
/// The temporary is created in the destination's own directory so the rename
/// stays within one filesystem, where it is atomic.
///
/// On Unix only the owner reads the temporary while it is written. It then
/// takes the mode of the file it replaces, or the one the umask gives a new
/// file. A destination that is a symbolic link is itself replaced by the
/// file; what it points to is left as it was, and gives the mode. What is no
/// file to replace, a device or a pipe, is written to once all is there.
pub(crate) fn write_through_temporary(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    if std::fs::metadata(path).is_ok_and(|at| !at.is_file() && !at.is_dir()) {
        return write_to_device(path, write);
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let (tmp, file) = create_unguessable(dir, 0o600)?;

    let write_result = (|| -> Result<()> {
        let mut writer = BufWriter::new(file);
        write(&mut writer)?;
        // The rename must not outrun the bytes: a BufWriter dropped without
        // flushing discards its tail, and `into_inner` reports that as an
        // error rather than swallowing it.
        let file = writer
            .into_inner()
            .map_err(|e| Error::Io(std::io::Error::other(e.to_string())))?;
        #[cfg(unix)]
        take_mode_of_destination(&file, path, dir);
        file.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_result {
        // Leave no debris behind, and leave the destination as it was.
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }

    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        Error::Io(e)
    })
}

/// Write what `write` writes to the device or the pipe at `path`. Neither has a position to
/// ask for or to go back to, so a file is written first.
fn write_to_device(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let (tmp, file) = create_unguessable(&std::env::temp_dir(), 0o600)?;
    let written = (|| {
        let mut writer = BufWriter::new(file);
        write(&mut writer)?;
        std::io::Write::flush(&mut writer)?;
        let mut device = OpenOptions::new().write(true).open(path)?;
        // What was a device when it was looked at may be a link to a file by now.
        if device.metadata()?.is_file() {
            return Err(Error::Io(std::io::Error::other(format!(
                "{} was replaced by a file while it was written",
                path.display()
            ))));
        }
        std::io::copy(&mut File::open(&tmp)?, &mut device)?;
        Ok(())
    })();
    let _ = std::fs::remove_file(&tmp);
    written
}

/// Create a file in `dir` under a name nobody can plant a file or a link at
/// beforehand; if something is there all the same, that is an error and it is
/// not opened. `mode` is the Unix mode the umask is applied to.
fn create_unguessable(dir: &Path, mode: u32) -> Result<(PathBuf, File)> {
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|e| Error::Io(std::io::Error::other(e.to_string())))?;
    let path = dir.join(format!(".pdf_oxide-{:032x}.tmp", u128::from_ne_bytes(random)));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, mode);
    #[cfg(not(unix))]
    let _ = mode;
    let file = options.open(&path)?;
    Ok((path, file))
}

/// Give `file` the owner and mode of what is at `path`, or, when nothing is
/// there, the mode a new file in `dir` gets. The owner is kept where the
/// process may set it; where it may not set the group, the group it has gets
/// what everyone gets. A filesystem that refuses the mode leaves the file
/// readable by its owner alone, which is logged.
#[cfg(unix)]
fn take_mode_of_destination(file: &File, path: &Path, dir: &Path) {
    use std::os::unix::fs::{fchown, MetadataExt, PermissionsExt};

    let mode = match std::fs::metadata(path) {
        Ok(existing) => {
            let mode = existing.mode();
            let kept_group = fchown(file, None, Some(existing.gid())).is_ok();
            let _ = fchown(file, Some(existing.uid()), None);
            Ok(if kept_group {
                mode
            } else {
                (mode & !0o070) | ((mode & 0o007) << 3)
            })
        },
        // The umask cannot be read without changing it for every thread, so
        // an empty file is created to see what it gives.
        Err(_) => create_unguessable(dir, 0o666).and_then(|(probe, created)| {
            let mode = created.metadata().map(|m| m.mode());
            let _ = std::fs::remove_file(&probe);
            Ok(mode?)
        }),
    };
    let set = mode.and_then(|mode| {
        let mode = mode & 0o777;
        if file.metadata()?.mode() & 0o777 != mode {
            file.set_permissions(std::fs::Permissions::from_mode(mode))?;
        }
        Ok(())
    });
    if let Err(e) = set {
        log::warn!("{}: the file's mode could not be set: {e}", path.display());
    }
}

#[cfg(test)]
#[path = "_tests/temporary_file__tests.rs"]
mod tests;
