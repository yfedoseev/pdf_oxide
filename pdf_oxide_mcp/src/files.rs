//! Which files a tool call may read and write, and how it writes them.

use std::ffi::OsString;
use std::fs;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io;
use std::path::{Path, PathBuf};

/// The path to use for `path` when the server is limited to `root`, itself
/// canonical: every link and `..` in it resolved, and the result under `root`.
/// What does not exist yet is taken as named, below the part that does.
/// Without a `root` it is `path`.
///
/// A path outside `root` is refused in the same words whether or not
/// something is there.
pub fn admit(path: &Path, root: Option<&Path>) -> Result<PathBuf, (i32, String)> {
    let Some(root) = root else {
        return Ok(path.to_path_buf());
    };
    let refused = || {
        let message = format!(
            "{} is outside the directory this server is limited to ({})",
            path.display(),
            root.display()
        );
        (-32603, message)
    };
    let asked = if path.as_os_str().is_empty() {
        Path::new(".")
    } else {
        path
    };
    let mut existing = std::path::absolute(asked).map_err(|_| refused())?;
    let mut missing: Vec<OsString> = Vec::new();
    let resolved = loop {
        if let Ok(real) = existing.canonicalize() {
            break real;
        }
        // A link that leads nowhere yet, or somewhere unreadable; and a `..`
        // below what does not exist, which has no file name.
        if existing.symlink_metadata().is_ok() {
            return Err(refused());
        }
        missing.push(existing.file_name().ok_or_else(refused)?.to_os_string());
        existing.pop();
    };
    if !resolved.starts_with(root) {
        return Err(refused());
    }
    Ok(missing.iter().rev().fold(resolved, |p, name| p.join(name)))
}

/// A private directory beside the output, holding what an extraction writes
/// until all of it is there. Removed with whatever is left in it.
pub struct Staging {
    pub dir: PathBuf,
}

impl Staging {
    pub fn in_dir(output_dir: &Path) -> io::Result<Self> {
        let random = || RandomState::new().build_hasher().finish();
        let dir = output_dir.join(format!(".pdf_oxide-{:016x}{:016x}", random(), random()));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        // Fails if anything is there.
        builder.create(&dir)?;
        Ok(Self { dir })
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// The names of the files in `dir`, sorted; none when it does not exist.
pub fn names_in(dir: &Path) -> io::Result<Vec<OsString>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut names = fs::read_dir(dir)?
        .map(|entry| Ok(entry?.file_name()))
        .collect::<io::Result<Vec<_>>>()?;
    names.sort();
    Ok(names)
}

/// Refuse `path` when something is there already, a link included.
pub fn refuse_existing(path: &Path) -> Result<(), (i32, String)> {
    if fs::symlink_metadata(path).is_ok() {
        return Err((
            -32603,
            format!(
                "{} already exists; nothing was written. Choose another output_path, or pass \
                 overwrite: true to replace it",
                path.display()
            ),
        ));
    }
    Ok(())
}

/// Put the staged file at `to`. With `overwrite` it replaces what is there and
/// keeps its permissions; a link is itself replaced, not written through.
/// Without, a file that appeared since it was checked for is an error.
pub fn place(staged: &Path, to: &Path, overwrite: bool) -> io::Result<()> {
    if overwrite {
        if let Ok(existing) = fs::metadata(to) {
            fs::set_permissions(staged, existing.permissions())?;
        }
        return fs::rename(staged, to);
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(to)?;
    io::copy(&mut fs::File::open(staged)?, &mut file)?;
    Ok(())
}
