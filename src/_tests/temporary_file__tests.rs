use super::*;
use std::io::Write;

fn names_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn test_each_temporary_has_a_name_of_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let (first, _) = create_unguessable(dir.path(), 0o600).unwrap();
    let (second, _) = create_unguessable(dir.path(), 0o600).unwrap();
    assert_ne!(first, second);
    assert_eq!(names_in(dir.path()).len(), 2);
}

#[test]
fn test_a_failed_write_leaves_the_destination_and_no_debris() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kept.pdf");
    std::fs::write(&path, b"before").unwrap();
    let failed = write_through_temporary(&path, |writer| {
        writer.write_all(b"half")?;
        Err(Error::InvalidOperation("stopped".to_string()))
    });
    assert!(failed.is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"before");
    assert_eq!(names_in(dir.path()), ["kept.pdf"]);
}

#[cfg(unix)]
#[test]
fn test_only_the_owner_reads_the_temporary_while_it_is_written() {
    use std::os::unix::fs::MetadataExt;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("new.pdf");
    let mut while_written = 0;
    write_through_temporary(&path, |writer| {
        while_written = writer.get_ref().metadata()?.mode() & 0o777;
        Ok(writer.write_all(b"done")?)
    })
    .unwrap();
    assert_eq!(while_written, 0o600);

    // A new file is as readable as any other the process creates.
    let ordinary = dir.path().join("ordinary");
    std::fs::write(&ordinary, b"").unwrap();
    let mode = |p: &Path| std::fs::metadata(p).unwrap().mode() & 0o777;
    assert_eq!(mode(&path), mode(&ordinary));
    assert_eq!(names_in(dir.path()), ["new.pdf", "ordinary"]);
}

/// Saving to `/dev/null` leaves it there. The link stands for it here, which a test that
/// fails may replace.
#[cfg(unix)]
#[test]
fn test_a_device_is_written_to_and_not_replaced() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.pdf");
    std::os::unix::fs::symlink("/dev/null", &path).unwrap();
    write_through_temporary(&path, |writer| Ok(writer.write_all(b"content")?)).unwrap();
    assert_eq!(std::fs::read_link(&path).unwrap(), Path::new("/dev/null"));
    assert_eq!(names_in(dir.path()), ["out.pdf"]);
}

/// Saving to a pipe gives its reader all that is written, by a writer that asks where it is.
#[cfg(unix)]
#[test]
fn test_a_pipe_is_written_to_and_not_replaced() {
    use std::os::unix::fs::FileTypeExt;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pipe");
    let made = std::process::Command::new("mkfifo").arg(&path).status();
    assert!(made.unwrap().success());
    let read = std::thread::spawn({
        let path = path.clone();
        move || std::fs::read(path).unwrap()
    });
    let content = vec![b'x'; 200_000];
    write_through_temporary(&path, |writer| {
        writer.write_all(&content)?;
        assert_eq!(std::io::Seek::stream_position(writer)?, 200_000);
        Ok(())
    })
    .unwrap();
    assert_eq!(read.join().unwrap(), content);
    assert!(std::fs::metadata(&path).unwrap().file_type().is_fifo());
}

/// What was a device when it was looked at, and is a file by the time it is opened, is left
/// as it is.
#[test]
fn test_a_file_put_in_the_place_of_a_device_is_not_written_to() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("out.pdf");
    std::fs::write(&path, "what was there").unwrap();
    let refused = write_to_device(&path, |writer| Ok(writer.write_all(b"new")?)).unwrap_err();
    let expected =
        format!("IO error: {} was replaced by a file while it was written", path.display());
    assert_eq!(refused.to_string(), expected);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "what was there");
}
