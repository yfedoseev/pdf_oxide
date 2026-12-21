use super::*;

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Model bytes reach the ONNX Runtime parser, so each source names an
/// immutable revision and carries the SHA-256 of the file it serves.
#[test]
fn test_every_model_source_is_pinned_to_a_revision_and_a_hash() {
    let pinned = |url: &str| {
        url.starts_with("https://")
            && !url.contains("/main/")
            && url.split('/').any(|segment| is_hex(segment, 40))
    };
    assert!(pinned(OcrLanguage::DET_URL), "{}", OcrLanguage::DET_URL);
    assert!(OcrLanguage::DET_URL.contains(DEEPGHS_REVISION));
    assert!(is_hex(OcrLanguage::DET_SHA256, 64));
    for language in OcrLanguage::ALL {
        let spec = language.spec();
        assert!(pinned(&spec.rec_url), "{}", spec.rec_url);
        assert!(pinned(&spec.dict_url), "{}", spec.dict_url);
        assert!(is_hex(&spec.rec_sha256, 64), "{language:?}");
        assert!(is_hex(&spec.dict_sha256, 64), "{language:?}");
    }
    let manifest: serde_json::Value =
        serde_json::from_str(&AutoExtractor::model_manifest()).unwrap();
    assert!(is_hex(manifest["detector"]["sha256"].as_str().unwrap(), 64));
    for entry in manifest["languages"].as_array().unwrap() {
        assert!(is_hex(entry["rec_sha256"].as_str().unwrap(), 64));
        assert!(is_hex(entry["dict_sha256"].as_str().unwrap(), 64));
    }
}

/// Serve `body` to every request on a local port; return the URL.
#[cfg(feature = "ocr")]
fn serve(body: Vec<u8>) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/model.onnx", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = stream.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                request.extend_from_slice(&buf[..n]);
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body);
        }
    });
    url
}

#[cfg(feature = "ocr")]
fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[cfg(feature = "ocr")]
#[test]
fn test_a_download_that_does_not_match_its_hash_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("rec.onnx");
    let url = serve(vec![7u8; 4096]);
    let err = AutoExtractor::http_fetch(&url, &dest, &sha256_hex(b"the real model")).unwrap_err();
    assert!(err.to_string().contains("SHA-256"), "{err}");
    assert!(!dest.exists(), "a mismatched download must not be cached");
}

#[cfg(feature = "ocr")]
#[test]
fn test_a_cached_file_that_does_not_match_is_fetched_again() {
    let dir = tempfile::tempdir().unwrap();
    let dest = dir.path().join("rec.onnx");
    std::fs::write(&dest, b"a poisoned cache entry").unwrap();
    let model = vec![9u8; 4096];
    let url = serve(model.clone());
    AutoExtractor::http_fetch(&url, &dest, &sha256_hex(&model)).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), model);
}

/// The OCR model is chosen from the document's own text: kana make it
/// Japanese and Hangul Korean, where both fell to Chinese and English;
/// Tamil, Telugu and Kannada have models of their own and are counted.
#[test]
fn test_ocr_language_follows_the_script_of_the_native_text() {
    let pick = AutoExtractor::ocr_language_for_text;
    assert_eq!(
        pick("\u{65E5}\u{672C}\u{8A9E}\u{306E}\u{30C6}\u{30AD}\u{30B9}\u{30C8}\u{3067}\u{3059}"),
        Some(OcrLanguage::Japanese)
    );
    assert_eq!(
        pick("\u{D55C}\u{AD6D}\u{C5B4} \u{D14D}\u{C2A4}\u{D2B8}"),
        Some(OcrLanguage::Korean)
    );
    assert_eq!(pick("\u{4E2D}\u{6587}\u{6587}\u{672C}"), Some(OcrLanguage::Chinese));
    assert_eq!(
        pick("\u{0BA4}\u{0BAE}\u{0BBF}\u{0BB4}\u{0BCD} \u{0BAE}\u{0BCA}\u{0BB4}\u{0BBF}"),
        Some(OcrLanguage::Tamil)
    );
    assert_eq!(pick("Plain English text with no other script"), None);
}

/// The JSON config is the options' wire format at every binding; a
/// misspelt key must be refused, not leave its setting at the default.
#[test]
fn test_options_json_with_an_unknown_key_is_refused() {
    assert!(serde_json::from_str::<AutoExtractOptions>(r#"{"min_text_confidance": 0.9}"#).is_err());
    let known: AutoExtractOptions =
        serde_json::from_str(r#"{"emit_placeholders": false}"#).expect("a known key parses");
    assert!(!known.emit_placeholders);
    let all = serde_json::to_string(&AutoExtractOptions::default()).expect("serialize");
    assert_eq!(serde_json::from_str::<AutoExtractOptions>(&all).ok(), Some(Default::default()));
}

/// A requested language whose models are not on disk is said, with the
/// files it lacks, before another language's models read the page: a
/// silent switch to English returned nothing for a Chinese page and
/// told nobody why.
#[cfg(feature = "ocr")]
#[test]
fn test_a_language_without_its_models_raises_a_warning() {
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(dir.path().join("det.onnx"), b"not a model").expect("det placeholder");
    let _ = crate::extractors::warnings::drain_global_warnings();
    let engine = AutoExtractor::load_ocr_engine_in(dir.path(), &["zh-Hant".to_string()]);
    assert!(engine.is_none(), "no recognition model at all");
    let warnings = crate::extractors::warnings::drain_global_warnings();
    let missing: Vec<_> = warnings
        .iter()
        .filter(|w| w.category == crate::extractors::warnings::WarningCategory::OcrModelMissing)
        .collect();
    assert_eq!(missing.len(), 1, "{warnings:?}");
    assert!(missing[0].message.contains("rec_chinese_cht.onnx"), "{}", missing[0].message);
}

/// A language is found by any of its common names, written with a hyphen
/// or an underscore: `chinese_traditional` and `zh-Hant` name the
/// Traditional Chinese pack. An unknown name read the files of a pack
/// that does not exist and fell back to English in silence.
#[test]
fn test_an_ocr_language_is_found_by_its_common_names() {
    for code in [
        "chinese_traditional",
        "traditional_chinese",
        "zh-Hant",
        "zh_hant",
        "zh-TW",
        "zh_tw",
        "zh-HK",
        "cht",
    ] {
        assert_eq!(OcrLanguage::from_code(code), Some(OcrLanguage::ChineseTraditional), "{code}");
    }
    for code in ["zh-Hans", "zh_cn", "zh-CN", "chinese_simplified"] {
        assert_eq!(OcrLanguage::from_code(code), Some(OcrLanguage::Chinese), "{code}");
    }
    assert_eq!(OcrLanguage::from_code("latin_en"), Some(OcrLanguage::English));
    assert_eq!(OcrLanguage::from_code("ja-JP"), Some(OcrLanguage::Japanese));
}

/// An OCR language code names model files in the cache directory, and a
/// code that is a path left it: `dir.join("/tmp/evil_dict.txt")` is
/// `/tmp/evil_dict.txt`. Only a plain identifier becomes a file name.
#[test]
fn test_an_ocr_language_code_that_is_a_path_names_no_file() {
    for code in ["/tmp/evil", "../../etc/x", "C:\\w", "a b", "..", "x/y"] {
        assert_eq!(AutoExtractor::ocr_lang_files(code), None, "{code:?}");
    }
    let dir = std::path::Path::new("/cache");
    let (rec, dict) = AutoExtractor::ocr_lang_files("klingon_v2").expect("a plain code");
    assert_eq!((rec.as_str(), dict.as_str()), ("rec_klingon_v2.onnx", "klingon_v2_dict.txt"));
    assert!(dir.join(&dict).starts_with(dir));
    // Known languages keep their provisioned names.
    assert!(AutoExtractor::ocr_lang_files("english").is_some());
}

#[test]
fn extract_mode_default_is_auto() {
    // README locked decision 2.
    assert_eq!(ExtractMode::default(), ExtractMode::Auto);
    assert_eq!(AutoExtractOptions::default().mode, ExtractMode::Auto);
}

#[test]
fn presets_have_expected_shape() {
    assert_eq!(AutoExtractOptions::fast().mode, ExtractMode::TextOnly);
    assert!(!AutoExtractOptions::fast().reconstruct_image_tables);
    assert_eq!(AutoExtractOptions::balanced().mode, ExtractMode::Auto);
    assert!(AutoExtractOptions::balanced().reconstruct_image_tables);
    assert_eq!(AutoExtractOptions::high_fidelity().mode, ExtractMode::Auto);
    assert!(AutoExtractOptions::high_fidelity()
        .min_text_confidence
        .is_some());
    // Default == balanced.
    assert_eq!(AutoExtractOptions::default(), AutoExtractOptions::balanced());
}

#[test]
fn builder_mirrors_ocrconfigbuilder_shape() {
    let o = AutoExtractOptions::builder()
        .mode(ExtractMode::ForceOcr)
        .reconstruct_image_tables(false)
        .ocr_languages(["en", "de"])
        .min_text_confidence(2.0) // clamps
        .force_ocr_pages([0, 2])
        .build();
    assert_eq!(o.mode, ExtractMode::ForceOcr);
    assert!(!o.reconstruct_image_tables);
    assert_eq!(o.ocr_languages, vec!["en".to_string(), "de".to_string()]);
    assert_eq!(o.min_text_confidence, Some(1.0)); // clamped
    assert_eq!(o.force_ocr_pages, vec![0, 2]);
}

#[test]
fn options_json_roundtrip_is_stable() {
    // The JSON wire is the C-ABI boundary (matches split-by-bookmarks).
    let o = AutoExtractOptions::high_fidelity();
    let js = serde_json::to_string(&o).expect("serialize");
    assert!(js.contains("\"mode\":\"auto\""));
    let back: AutoExtractOptions = serde_json::from_str(&js).expect("deserialize");
    assert_eq!(o, back);
    // Partial JSON fills via #[serde(default)] (forward-compat).
    let partial: AutoExtractOptions =
        serde_json::from_str(r#"{"mode":"force_ocr"}"#).expect("partial");
    assert_eq!(partial.mode, ExtractMode::ForceOcr);
    assert!(partial.reconstruct_image_tables); // from Default(=balanced)
}

#[test]
fn reason_and_enum_wire_tokens_are_snake_case_frozen() {
    // Frozen append-only wire tokens (PadesLevel lesson).
    assert_eq!(
        serde_json::to_string(&ReasonCode::OcrRequestedButUnavailable).unwrap(),
        "\"ocr_requested_but_unavailable\""
    );
    assert_eq!(
        serde_json::to_string(&ExtractSource::ImageTableRecovery).unwrap(),
        "\"image_table_recovery\""
    );
    assert_eq!(serde_json::to_string(&PageKind::ImageText).unwrap(), "\"image_text\"");
}

#[test]
fn quad_from_xywh_is_tl_tr_br_bl() {
    let q = Quad::from_xywh(10.0, 20.0, 30.0, 40.0);
    assert_eq!(q.points[0], [10.0, 60.0]); // tl
    assert_eq!(q.points[2], [40.0, 20.0]); // br
}

// ── classifier (pure, injected primitives — no PdfDocument) ──

fn sig() -> PageSignals {
    PageSignals {
        text_glyph_count: 0,
        text_area_ratio: 0.0,
        image_area_ratio: 0.0,
        codec: ImageCodecClass::None,
        invisible_text_ratio: 0.0,
        garbled_ratio: 0.0,
        fragmented_word_ratio: 0.0,
        consecutive_repeat_ratio: 0.0,
        vector_path_density: 0.0,
        vector_path_count: 0,
        has_reliable_structure: false,
        producer_prior: ProducerPrior::Unknown,
        page_is_empty: false,
    }
}

/// A page with no glyphs is classified by its images, paths and
/// structure alone: its text's render modes, garbling, fragmented and
/// repeated words change nothing, so a reader that need not gather them
/// may leave them at zero. Nor is such a page ever a text layer, the one
/// kind the text-quality gate can override.
#[test]
fn test_a_page_without_glyphs_is_classified_alike_whatever_its_text_signals() {
    let mut seed = 0x51a7_e5c0_9d3b_11f7u64;
    let mut next = move |m: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % m
    };
    let unit = |v: u64| v as f32 / 1000.0;
    let opts = AutoExtractOptions::balanced();
    let codecs = [
        ImageCodecClass::None,
        ImageCodecClass::Ccitt,
        ImageCodecClass::Jbig2,
        ImageCodecClass::Dct,
        ImageCodecClass::Other,
    ];
    let priors = [
        ProducerPrior::Scanner,
        ProducerPrior::Authoring,
        ProducerPrior::Unknown,
    ];
    let mut kinds = std::collections::HashSet::new();
    for _ in 0..20_000 {
        let mut s = sig();
        s.image_area_ratio = if next(4) == 0 { 0.0 } else { unit(next(1001)) };
        s.codec = codecs[next(5) as usize];
        s.vector_path_count = [0, 1, 10, 23, 24, 25, 400][next(7) as usize];
        s.vector_path_density = unit(next(1001));
        s.has_reliable_structure = next(2) == 0;
        s.producer_prior = priors[next(3) as usize];
        s.page_is_empty = next(3) == 0;
        // No glyph covers any of the page.
        s.text_area_ratio = 0.0;
        let neutral = s;
        s.invisible_text_ratio = unit(next(1001));
        s.garbled_ratio = unit(next(1001));
        s.fragmented_word_ratio = unit(next(1001));
        s.consecutive_repeat_ratio = unit(next(1001));
        let (kind, _, _) = classify_from_signals(&s, &opts);
        let (neutral_kind, _, _) = classify_from_signals(&neutral, &opts);
        assert_eq!(kind, neutral_kind, "{s:?}");
        assert_ne!(kind, PageKind::TextLayer, "{s:?}");
        kinds.insert(format!("{kind:?}"));
    }
    assert!(kinds.len() >= 2, "kinds reached: {kinds:?}");
}

/// Text of `n` letters, in words of five.
fn words(n: usize) -> String {
    "abcde ".repeat(n / 5)
}

#[test]
fn test_codes_that_map_to_words_of_punctuation_leave_the_text_to_be_judged() {
    // A standard encoding laid over another script's glyphs: every code
    // maps, to marks and symbols.
    let soup = ". *( )+( ,-( ! ! \"# $%& '() y/3 = 9 / : ( / ^ .(:& #$ ! & , / ( ! 1L";
    assert_eq!(mapping_evidence(counts(0, 0), soup), MappingEvidence::Unknown);
    // Dot leaders repeat one word, counted once: a contents page stays mapped.
    let contents = "Contents 1 Introduction . . . . . . . . . . 1 2 Methods . . . . . . . 3";
    assert_eq!(mapping_evidence(counts(0, 0), contents), MappingEvidence::Mapped);
}

fn counts(unmapped: u32, guessed: u32) -> Option<crate::extractors::text::CodeMapping> {
    Some(crate::extractors::text::CodeMapping { unmapped, guessed })
}

#[test]
fn test_codes_that_all_mapped_are_mapped_evidence() {
    assert_eq!(mapping_evidence(counts(0, 0), &words(200)), MappingEvidence::Mapped);
    // A few codes without a value among many mapped ones stay mapped.
    assert_eq!(mapping_evidence(counts(3, 0), &words(200)), MappingEvidence::Mapped);
}

#[test]
fn test_unmapped_codes_past_the_limit_make_the_layer_unusable() {
    // 120 codes dropped as unmapped beside 30 shown: 80% have no value.
    assert_eq!(mapping_evidence(counts(120, 0), &words(30)), MappingEvidence::Unmapped(0.8));
    assert_eq!(
        text_quality_gate_with("readable looking text here", MappingEvidence::Unmapped(0.8)),
        Some(ReasonCode::GlyphMappingMissing)
    );
}

#[test]
fn test_a_kept_replacement_character_is_not_counted_as_shown() {
    // 20 mapped letters and 6 unmapped codes kept as U+FFFD: 6 of 26
    // codes have no value, past a fifth, whether or not they are kept.
    let kept = format!("{} {}", "abcde ".repeat(4), "\u{FFFD}".repeat(6));
    let dropped = "abcde ".repeat(4);
    assert_eq!(mapping_evidence(counts(6, 0), &kept), mapping_evidence(counts(6, 0), &dropped));
    assert!(matches!(mapping_evidence(counts(6, 0), &dropped), MappingEvidence::Unmapped(_)));
}

#[test]
fn test_guessed_codes_or_no_counts_leave_the_text_to_be_judged() {
    assert_eq!(mapping_evidence(counts(0, 5), &words(200)), MappingEvidence::Unknown);
    assert_eq!(mapping_evidence(None, &words(200)), MappingEvidence::Unknown);
    assert_eq!(mapping_evidence(counts(0, 0), ""), MappingEvidence::Unknown);
    let frag = "a b c d e f g h i j k l m n o p q r s t";
    assert_eq!(
        text_quality_gate_with(frag, MappingEvidence::Unknown),
        text_quality_gate(frag),
        "with no evidence the text gate decides"
    );
}

#[test]
fn test_mapped_short_tokens_pass_but_mapped_replacement_text_does_not() {
    let short = "a an to be is it of on at by in up so no we he me us do go";
    assert!(text_quality_gate(short).is_some(), "the text gate alone flags it");
    assert_eq!(text_quality_gate_with(short, MappingEvidence::Mapped), None);
    let tofu: String = "\u{E000}".repeat(40);
    assert_eq!(
        text_quality_gate_with(&tofu, MappingEvidence::Mapped),
        Some(ReasonCode::GlyphMappingMissing),
        "codes mapped to private-use characters are still unusable"
    );
}

#[test]
fn test_mapped_punctuation_soup_is_unusable_but_a_dotted_contents_page_is_not() {
    let soup = ",- ./+.( ,/.0, .'.( 1.$.$$#.$.'!.$..& ?@''/ ?/&'3 ?&'@ ,-( ! ! \"# $%&";
    assert_eq!(
        text_quality_gate_with(soup, MappingEvidence::Mapped),
        Some(ReasonCode::TextLayerBelowThreshold)
    );
    let contents = "Contents 1 Introduction . . . . . . . . . . . . . . . . . . . 1 \
                        2 Methods . . . . . . . . . . . . . . . . . . . . . . . 3 \
                        3 Results ...................................... 7";
    assert_eq!(text_quality_gate_with(contents, MappingEvidence::Mapped), None);
    // Letters of any script count as letters.
    let other_script = "Перв. примен. Справ. № Подп. и дата Взам. инв. № Инв. № дубл.";
    assert_eq!(text_quality_gate_with(other_script, MappingEvidence::Mapped), None);
}

#[test]
fn quality_gate_flags_cid_garbage_and_passes_clean() {
    let garbage: String = "\u{FFFD}".repeat(40);
    assert_eq!(text_quality_gate(&garbage), Some(ReasonCode::GlyphMappingMissing));
    assert_eq!(
        text_quality_gate("The quick brown fox jumps over the lazy dog repeatedly."),
        None
    );
}

#[test]
fn quality_gate_catches_column_scramble_and_fragmentation() {
    // Critical fragmentation hard-trigger (every glyph split).
    let frag = "a b c d e f g h i j k l m n o p q r s t";
    assert_eq!(text_quality_gate(frag), Some(ReasonCode::GlyphMappingMissing));
    // Consecutive-repeat / 2-column scramble.
    let scramble = "alpha alpha beta beta gamma gamma delta delta epsilon epsilon zeta zeta";
    assert_eq!(text_quality_gate(scramble), Some(ReasonCode::TextLayerBelowThreshold));
}

#[test]
fn quality_gate_does_not_flag_dense_cjk_prose_as_fragmented() {
    // Real Japanese sentence about cats (no inter-word spaces — this
    // script never has them). Naturally clusters into short 1-3
    // character "words" once split at whatever boundary a caller
    // uses; that must not read as glyph-per-span CMap breakage the
    // way it legitimately would for Latin text.
    let ja = "ネコ 猫 は 狭義 に は 食肉目 ネコ科 ネコ属 に 分類 される \
                  リビア ヤマネコ が 家畜 化 された イエネコ に 対する 通称 である";
    assert_eq!(
        text_quality_gate(ja),
        None,
        "dense CJK prose must not trigger the text-quality gate"
    );
    assert!(is_cjk_dominant_text(ja));
    assert!(!is_cjk_dominant_text("The quick brown fox jumps over the lazy dog."));
}

#[test]
fn cascade_empty_scanned_sparse_over_scan_hybrid_textlayer() {
    // Empty.
    let mut s = sig();
    s.page_is_empty = true;
    assert_eq!(classify_from_signals(&s, &AutoExtractOptions::balanced()).0, PageKind::Empty);

    // Pure scan (CCITT) → high-confidence Scanned.
    let mut s = sig();
    s.image_area_ratio = 0.97;
    s.codec = ImageCodecClass::Ccitt;
    let (k, c, _) = classify_from_signals(&s, &AutoExtractOptions::balanced());
    assert_eq!(k, PageKind::Scanned);
    assert!(c >= 0.95);

    // Sparse text over a scan (case G — the headline fix): a tiny
    // header must NOT classify as TextLayer. Its clean, visible glyphs
    // are kept alongside the OCR of the scan: Mixed.
    let mut s = sig();
    s.image_area_ratio = 0.95;
    s.text_glyph_count = 60; // a Bates/header line
    s.text_area_ratio = 0.02; // but covers ~nothing
    assert_eq!(classify_from_signals(&s, &AutoExtractOptions::balanced()).0, PageKind::Mixed);

    // Hybrid: real text + sub-page image (cases D/S).
    let mut s = sig();
    s.text_glyph_count = 800;
    s.text_area_ratio = 0.5;
    s.image_area_ratio = 0.25;
    assert_eq!(
        classify_from_signals(&s, &AutoExtractOptions::balanced()).0,
        PageKind::ImageText
    );

    // Clean born-digital → TextLayer; structure boosts confidence.
    let mut s = sig();
    s.text_glyph_count = 1200;
    s.text_area_ratio = 0.6;
    s.has_reliable_structure = true;
    let (k, c, r) = classify_from_signals(&s, &AutoExtractOptions::balanced());
    assert_eq!(k, PageKind::TextLayer);
    assert_eq!(r, ReasonCode::NativeTextHighConfidence);
    assert!(c >= 0.90);
}

/// OCR text below 0.70 character-weighted confidence is flagged, not
/// reported clean; the confidence was computed and then dropped.
#[test]
fn test_low_confidence_ocr_text_is_flagged() {
    assert_eq!(ocr_result_reason(Some(0.42)), ReasonCode::OcrLowConfidence);
    assert_eq!(ocr_result_reason(Some(0.91)), ReasonCode::Ok);
    assert_eq!(ocr_result_reason(None), ReasonCode::Ok);
}

/// A scan with a vector stamp ("PAID") is mixed: the stamp's glyphs are
/// kept and merged with the OCR of the raster. Mixed was never returned,
/// so the stamp was dropped for OCR alone. An invisible OCR layer, or
/// garbled glyphs, do not make a page mixed.
#[test]
fn test_a_scan_with_visible_native_glyphs_is_mixed() {
    let mut s = sig();
    s.image_area_ratio = 0.97;
    s.text_glyph_count = 4; // "PAID"
    s.text_area_ratio = 0.01;
    let (kind, _, reason) = classify_from_signals(&s, &AutoExtractOptions::balanced());
    assert_eq!(kind, PageKind::Mixed);
    assert_eq!(reason, ReasonCode::TextLayerBelowThreshold);

    let mut invisible = s;
    invisible.invisible_text_ratio = 1.0;
    assert_eq!(
        classify_from_signals(&invisible, &AutoExtractOptions::balanced()).0,
        PageKind::Scanned
    );
    let mut garbled = s;
    garbled.garbled_ratio = 0.9;
    assert_eq!(
        classify_from_signals(&garbled, &AutoExtractOptions::balanced()).0,
        PageKind::Scanned
    );
}

#[test]
fn cascade_keeps_good_ocr_sidecar_over_scan() {
    // Case C/C2: scan + usable invisible OCR text → keep the text.
    let mut s = sig();
    s.image_area_ratio = 0.96;
    s.text_glyph_count = 1500;
    s.text_area_ratio = 0.55;
    s.invisible_text_ratio = 0.95;
    assert_eq!(
        classify_from_signals(&s, &AutoExtractOptions::balanced()).0,
        PageKind::TextLayer
    );
}

#[test]
fn summary_is_aggregate_only_never_forced_mode() {
    use PageKind::*;
    assert_eq!(summarise(&[]), DocumentSummary::Empty);
    assert_eq!(summarise(&[Empty, Empty]), DocumentSummary::Empty);
    assert_eq!(
        summarise(&[TextLayer, TextLayer, TextLayer, TextLayer, Empty]),
        DocumentSummary::MostlyText
    );
    assert_eq!(summarise(&[Scanned, Scanned, Scanned, Scanned]), DocumentSummary::MostlyScanned);
    // Heterogeneous doc (case Q) stays Mixed — not forced.
    assert_eq!(summarise(&[TextLayer, Scanned, ImageText, Scanned]), DocumentSummary::Mixed);
}

#[test]
fn auto_extractor_construction_is_cheap_and_infallible() {
    // No I/O, never downloads.
    assert_eq!(AutoExtractor::new().options().mode, ExtractMode::Auto);
    assert_eq!(AutoExtractor::default().options().mode, ExtractMode::Auto);
    assert_eq!(AutoExtractor::text_only().options().mode, ExtractMode::TextOnly);
    let ae = AutoExtractor::with(AutoExtractOptions::high_fidelity());
    assert!(ae.options().min_text_confidence.is_some());
    // Manifest is static + network-free; cache dir is pure.
    // (The v0.3.51 manifest is JSON listing the shared detector
    // `det.onnx` + per-language recognition models; it contains no
    // plural "models" token. Assert the canonical cross-binding
    // invariant the Node/C# parity tests also use — the stale
    // `.contains("models")` was always false, a pre-existing FIPS
    // CI red from the v0.3.51 manifest rewrite.)
    let mm = AutoExtractor::model_manifest();
    assert!(mm.contains("det.onnx") && mm.contains("english"));
    assert!(AutoExtractor::model_cache_dir()
        .to_string_lossy()
        .contains("pdf_oxide"));
}
