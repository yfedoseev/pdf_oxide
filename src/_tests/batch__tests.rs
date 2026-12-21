use super::*;

#[test]
fn test_batch_processor_creation() {
    let processor = BatchProcessor::new();
    assert!(processor.progress.is_none());
}

#[test]
fn test_batch_processor_with_progress() {
    let processor = BatchProcessor::new().with_progress(Box::new(|done, total| {
        assert!(done <= total);
    }));
    assert!(processor.progress.is_some());
}

#[test]
fn test_batch_processor_empty_list() {
    let processor = BatchProcessor::new();
    let results = processor.extract_text_from_files(&[]);
    assert!(results.is_empty());
}

#[test]
fn test_batch_processor_nonexistent_file() {
    let processor = BatchProcessor::new();
    let results = processor.extract_text_from_files(&[Path::new("/nonexistent.pdf")]);
    assert_eq!(results.len(), 1);
    assert!(results[0].text.is_err());
    assert_eq!(results[0].page_count, 0);
}

#[test]
fn test_batch_summary_empty() {
    let summary = BatchSummary::from_results(&[]);
    assert_eq!(summary.total, 0);
    assert_eq!(summary.succeeded, 0);
    assert_eq!(summary.failed, 0);
}

#[test]
fn test_batch_summary_from_results() {
    let results = vec![
        BatchResult {
            path: PathBuf::from("good.pdf"),
            text: Ok("Hello world".to_string()),
            time_ms: 100,
            page_count: 5,
        },
        BatchResult {
            path: PathBuf::from("bad.pdf"),
            text: Err(Error::InvalidPdf("test".to_string())),
            time_ms: 50,
            page_count: 0,
        },
    ];
    let summary = BatchSummary::from_results(&results);
    assert_eq!(summary.total, 2);
    assert_eq!(summary.succeeded, 1);
    assert_eq!(summary.failed, 1);
    assert_eq!(summary.total_chars, 11);
    assert_eq!(summary.total_pages, 5);
    assert_eq!(summary.total_time_ms, 150);
}

#[test]
fn test_batch_result_fixture() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("simple.pdf");

    let processor = BatchProcessor::new();
    let results = processor.extract_text_from_files(&[fixture.as_path()]);
    assert_eq!(results.len(), 1);
    assert!(results[0].text.is_ok());
    assert!(results[0].page_count > 0);
    assert!(results[0].time_ms < 10_000);
}
