mod extract;
mod files;
mod protocol;

use std::ffi::OsString;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

const USAGE: &str = "usage: pdf-oxide-mcp [--root DIR]";

/// The directory `--root DIR` (or `--root=DIR`) limits the server to, with
/// every link in it resolved. An argument that is not understood is an error:
/// a misspelt `--root` must not start a server without a limit.
fn root_argument(args: impl IntoIterator<Item = OsString>) -> Result<Option<PathBuf>, String> {
    let mut args = args.into_iter();
    let mut root = None;
    while let Some(arg) = args.next() {
        let dir = if arg == "--root" {
            args.next()
                .ok_or(format!("--root needs a directory; {USAGE}"))?
        } else if let Some(dir) = arg.to_str().and_then(|a| a.strip_prefix("--root=")) {
            OsString::from(dir)
        } else {
            return Err(format!("unknown argument {}; {USAGE}", arg.to_string_lossy()));
        };
        let dir = PathBuf::from(dir);
        let resolved = dir
            .canonicalize()
            .map_err(|e| format!("--root {}: {e}", dir.display()))?;
        if !resolved.is_dir() {
            return Err(format!("--root {} is not a directory", dir.display()));
        }
        if root.replace(resolved).is_some() {
            return Err(format!("--root is given twice; {USAGE}"));
        }
    }
    Ok(root)
}

fn main() {
    let root = match root_argument(std::env::args_os().skip(1)) {
        Ok(root) => root,
        Err(e) => {
            eprintln!("pdf-oxide-mcp: {e}");
            std::process::exit(2);
        },
    };
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("stdin read error: {e}");
                break;
            },
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(response) = protocol::handle_message(trimmed, root.as_deref()) {
            let _ = writeln!(stdout, "{response}");
            let _ = stdout.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root_of(args: &[&str]) -> Result<Option<PathBuf>, String> {
        root_argument(args.iter().map(OsString::from))
    }

    #[test]
    fn test_the_root_argument_is_an_existing_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_str().unwrap();
        let real = dir.path().canonicalize().unwrap();
        assert_eq!(root_of(&[]).unwrap(), None);
        assert_eq!(root_of(&["--root", path]).unwrap(), Some(real.clone()));
        assert_eq!(root_of(&[&format!("--root={path}")]).unwrap(), Some(real));
        assert!(root_of(&["--root"]).is_err());
        assert!(root_of(&["--root", &format!("{path}/absent")]).is_err());
        assert!(root_of(&["--root", path, "--root", path]).is_err());
    }

    #[test]
    fn test_an_argument_that_is_not_understood_does_not_start_the_server() {
        assert!(root_of(&["--roots", "/"]).unwrap_err().contains("--roots"));
    }
}
