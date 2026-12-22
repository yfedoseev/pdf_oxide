use super::*;

#[test]
fn test_metrics_default() {
    let metrics = ExtractionMetrics::default();
    assert_eq!(metrics.total_characters, 0);
    assert_eq!(metrics.total_words, 0);
}

#[test]
fn test_quality_score_baseline() {
    let metrics = ExtractionMetrics::default();
    assert!((metrics.estimate_quality_score() - 7.0).abs() < 0.01);
}

#[test]
fn test_quality_score_with_hyphenation() {
    let metrics = ExtractionMetrics {
        hyphenated_words_reconstructed: 50,
        ..Default::default()
    };
    let score = metrics.estimate_quality_score();
    assert!(score > 7.0);
    assert!(score <= 10.0);
}

#[test]
fn test_quality_score_capped_at_10() {
    let metrics = ExtractionMetrics {
        hyphenated_words_reconstructed: 1000,
        agl_fallback_mappings: 1000,
        cjk_characters_detected: 1000,
        rtl_characters_detected: 1000,
        ..Default::default()
    };
    assert!(metrics.estimate_quality_score() <= 10.0);
}

#[test]
fn test_metrics_to_json() {
    let metrics = ExtractionMetrics {
        total_characters: 1000,
        total_words: 200,
        ..Default::default()
    };
    let json = metrics.to_json();
    assert!(json.contains("1000"));
    assert!(json.contains("200"));
}

#[test]
fn test_metrics_to_csv_row() {
    let metrics = ExtractionMetrics {
        total_characters: 1000,
        ..Default::default()
    };
    let csv = metrics.to_csv_row();
    assert!(csv.starts_with("1000,"));
}

#[test]
fn test_metrics_to_yaml() {
    let metrics = ExtractionMetrics {
        total_characters: 1000,
        ..Default::default()
    };
    let yaml = metrics.to_yaml();
    assert!(yaml.contains("total_characters: 1000"));
}

#[test]
fn test_batch_metrics_add_document() {
    let mut batch = BatchMetrics::default();
    let doc1 = ExtractionMetrics {
        total_characters: 500,
        ..Default::default()
    };
    batch.add_document(doc1);
    assert_eq!(batch.total_characters, 500);
    assert_eq!(batch.documents.len(), 1);
}

#[test]
fn test_batch_metrics_average_quality_score() {
    let mut batch = BatchMetrics::default();
    let doc1 = ExtractionMetrics::default(); // Score 7.0
    let doc2 = ExtractionMetrics {
        hyphenated_words_reconstructed: 100,
        ..Default::default()
    }; // Higher score
    batch.add_document(doc1);
    batch.add_document(doc2);
    let avg = batch.average_quality_score();
    assert!(avg > 7.0);
    assert!(avg < 10.0);
}

#[test]
fn test_batch_metrics_empty_average() {
    let batch = BatchMetrics::default();
    assert_eq!(batch.average_quality_score(), 0.0);
}

#[test]
fn test_batch_metrics_to_csv() {
    let mut batch = BatchMetrics::default();
    batch.add_document(ExtractionMetrics::default());
    let csv = batch.to_csv();
    assert!(csv.contains("characters,words,boundaries"));
}

#[test]
fn test_batch_metrics_to_json() {
    let mut batch = BatchMetrics::default();
    batch.add_document(ExtractionMetrics {
        total_characters: 500,
        ..Default::default()
    });
    let json = batch.to_json();
    assert!(json.contains("\"document_count\""));
    assert!(json.contains("500"));
    assert!(json.contains("\"documents\""));
}

#[test]
fn test_metrics_with_all_fields() {
    let metrics = ExtractionMetrics {
        total_characters: 5000,
        total_words: 1000,
        word_boundaries_detected: 800,
        hyphenated_words_reconstructed: 50,
        agl_fallback_mappings: 20,
        density_adaptive_applications: 100,
        cjk_characters_detected: 200,
        rtl_characters_detected: 50,
        detected_script: Some("Latin+CJK".to_string()),
        extraction_time_ms: 500,
        inferred_document_type: Some("Academic".to_string()),
    };
    let quality = metrics.estimate_quality_score();
    assert!(quality > 7.0);
    assert!(quality <= 10.0);

    // Verify JSON export includes all fields
    let json = metrics.to_json();
    assert!(json.contains("5000"));
    assert!(json.contains("1000"));
    assert!(json.contains("Latin+CJK"));
}

#[test]
fn test_quality_score_with_cjk_and_rtl() {
    let metrics = ExtractionMetrics {
        cjk_characters_detected: 500,
        rtl_characters_detected: 200,
        ..Default::default()
    };
    let score = metrics.estimate_quality_score();
    // Should have script complexity bonus
    assert!(score > 7.0);
    assert!(score <= 10.0);
}

#[test]
fn test_metrics_csv_row_with_script() {
    let metrics = ExtractionMetrics {
        total_characters: 1000,
        detected_script: Some("Arabic".to_string()),
        ..Default::default()
    };
    let csv = metrics.to_csv_row();
    assert!(csv.contains("Arabic"));
}

#[test]
fn test_metrics_csv_row_without_script() {
    let metrics = ExtractionMetrics {
        total_characters: 1000,
        detected_script: None,
        ..Default::default()
    };
    let csv = metrics.to_csv_row();
    assert!(csv.contains(",-"));
}

#[test]
fn test_batch_metrics_multiple_documents() {
    let mut batch = BatchMetrics::default();
    for i in 0..5 {
        let metrics = ExtractionMetrics {
            total_characters: 1000 * (i + 1),
            hyphenated_words_reconstructed: 10 * i,
            ..Default::default()
        };
        batch.add_document(metrics);
    }
    assert_eq!(batch.documents.len(), 5);
    assert_eq!(batch.total_characters, 15000);
    let avg = batch.average_quality_score();
    assert!(avg > 7.0);
}
