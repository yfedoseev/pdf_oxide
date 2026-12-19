//! Each knob of `ExtractionProfile` either changes extraction or says that it
//! does not, and no built-in profile promises a behaviour the engine lacks.
//!
//! Three knobs reach the engine: `tj_offset_threshold` (the `TJ` offset that
//! makes a word gap, ISO 32000-1:2008 §9.4.4), `word_margin_ratio` and
//! `use_adaptive_threshold` (the font-scaled form of that threshold). The
//! other five are read by nothing, so they are deprecated and every built-in
//! profile leaves the three detection switches off.

#![allow(deprecated)] // reads and sets the deprecated knobs on purpose

use pdf_oxide::config::ExtractionProfile;
use pdf_oxide::PdfDocument;

/// One line drawn as a single `TJ` whose kerning between letter pairs is
/// -90/1000 em: a word gap under a -80 threshold, kerning under -120.
fn kerned_line_pdf() -> Vec<u8> {
    let content =
        b"BT /F1 12 Tf 72 720 Td [(ab) -90 (cd) -90 (ef) -90 (gh) -300 (ij)] TJ ET".to_vec();
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(&content);
    stream.extend_from_slice(b"\nendstream");
    let objs: [&[u8]; 4] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>",
        &stream,
    ];
    for (i, body) in objs.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref_at = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn words_with(profile: ExtractionProfile) -> Vec<String> {
    let doc = PdfDocument::from_bytes(kerned_line_pdf()).unwrap();
    doc.extract_words_with_thresholds(0, None, Some(profile))
        .unwrap()
        .into_iter()
        .map(|w| w.text)
        .collect()
}

fn built_in_profiles() -> Vec<ExtractionProfile> {
    let profiles: Vec<ExtractionProfile> = ExtractionProfile::all_profiles()
        .iter()
        .map(|name| ExtractionProfile::by_name(name).expect("listed profile resolves"))
        .collect();
    assert_eq!(profiles.len(), 9);
    profiles
}

#[test]
fn test_no_built_in_profile_switches_on_a_detection_the_engine_does_not_run() {
    for p in built_in_profiles() {
        assert!(
            !p.enable_email_detection
                && !p.enable_citation_detection
                && !p.enable_document_type_detection,
            "{} promises a detection no extraction code performs",
            p.name
        );
    }
}

#[test]
fn test_tj_offset_threshold_decides_the_word_gap() {
    let tight = ExtractionProfile {
        tj_offset_threshold: -120.0,
        ..ExtractionProfile::CONSERVATIVE
    };
    let loose = ExtractionProfile {
        tj_offset_threshold: -80.0,
        ..ExtractionProfile::CONSERVATIVE
    };
    assert_eq!(words_with(tight), ["abcdefgh", "ij"]);
    assert_eq!(words_with(loose), ["ab", "cd", "ef", "gh", "ij"]);
}

#[test]
fn test_adaptive_threshold_scales_by_word_margin_ratio() {
    // Adaptive: threshold = -(space width 278 × 12 pt × ratio) / 1000 in
    // text-space thousandths; the -90 kerning is a gap only for a small ratio.
    let adaptive = |ratio: f32| ExtractionProfile {
        use_adaptive_threshold: true,
        word_margin_ratio: ratio,
        tj_offset_threshold: -1000.0,
        ..ExtractionProfile::CONSERVATIVE
    };
    let small = words_with(adaptive(0.01));
    let large = words_with(adaptive(50.0));
    assert_ne!(small, large, "word_margin_ratio had no effect");
    let static_only = ExtractionProfile {
        use_adaptive_threshold: false,
        ..adaptive(0.01)
    };
    assert_ne!(words_with(static_only), small, "use_adaptive_threshold had no effect");
}

#[test]
fn test_deprecated_knobs_leave_the_words_unchanged() {
    for base in built_in_profiles() {
        let flipped = ExtractionProfile {
            space_threshold_em_ratio: base.space_threshold_em_ratio * 4.0 + 1.0,
            space_char_multiplier: base.space_char_multiplier * 4.0 + 1.0,
            enable_document_type_detection: true,
            enable_email_detection: true,
            enable_citation_detection: true,
            ..base.clone()
        };
        assert_eq!(words_with(base.clone()), words_with(flipped), "{}", base.name);
    }
}
