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
