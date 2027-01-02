use super::*;

/// The operators `parse_content_stream` reads from `data` that `keep`
/// selects, and the ones [`for_each_wanted_operator`] hands over for the
/// same names.
fn both_readings(
    data: &[u8],
    names: &[&[u8]],
    keep: impl Fn(&Operator) -> bool,
) -> (Vec<Operator>, Vec<Operator>) {
    let full: Vec<Operator> = parse_content_stream(data)
        .unwrap()
        .into_iter()
        .filter(|op| keep(op))
        .collect();
    let mut lean = Vec::new();
    for_each_wanted_operator(
        data,
        |op| names.contains(&op),
        |op| {
            if keep(&op) {
                lean.push(op);
            }
        },
    );
    (full, lean)
}

fn text_and_marks(op: &Operator) -> bool {
    matches!(
        op,
        Operator::BeginMarkedContent { .. }
            | Operator::BeginMarkedContentDict { .. }
            | Operator::EndMarkedContent
            | Operator::Tj { .. }
            | Operator::TJ { .. }
            | Operator::Quote { .. }
            | Operator::DoubleQuote { .. }
            | Operator::Do { .. }
    )
}

const TEXT_NAMES: &[&[u8]] = &[b"BMC", b"BDC", b"EMC", b"Tj", b"TJ", b"'", b"\"", b"Do"];

/// The operators a reader wants come out as the full parser reads them,
/// whatever lies between: strings and arrays that hold operator names,
/// dictionaries, comments, keyword operands and an inline image whose
/// data looks like operators.
#[test]
fn test_wanted_operators_read_as_the_full_parser_reads_them() {
    let data = b"q 1 0 0 1 10 20 cm /P0 BMC % Tj in a comment\n\
            BT /F1 9 Tf (a \\) Tj \\(nested\\) (deep) EMC) Tj [(x) -120 <4142> 3.5 (y)] TJ \
            1 2 (q) \" (z) ' ET EMC /Span << /MCID 3 /ActualText (EMC Do) >> BDC \
            /Fm0 Do << /K [1 2] >> pop true false null Do EMC \
            BI /W 2 /H 1 /BPC 8 /CS /G ID \x00Tj\xff EI /Im1 Do \
            /Tag /Props BDC [ (TJ) ] TJ <7A7A> Tj EMC Q";
    let (full, lean) = both_readings(data, TEXT_NAMES, text_and_marks);
    assert!(full.len() >= 10, "the stream shows text and marks: {full:?}");
    assert_eq!(lean, full);
}

/// The placement reader's operators come out as the full parser reads
/// them, an inline image's included, with the matrix operands exact.
#[test]
fn test_graphics_state_and_image_operators_read_as_the_full_parser_reads_them() {
    let data = b"q 0.5 0 0 .25 -3.75 +12 cm 100 200 m 300 400 l S /Im0 Do Q \
            q 2 0 0 2 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G /F /AHx ID 7F> EI Q \
            BT (Do q Q cm) Tj ET 1 0 0 1 5 5 cm /Fm0 Do";
    let keep = |op: &Operator| {
        matches!(
            op,
            Operator::SaveState
                | Operator::RestoreState
                | Operator::Cm { .. }
                | Operator::Do { .. }
                | Operator::InlineImage { .. }
        )
    };
    let (full, lean) = both_readings(data, &[b"q", b"Q", b"cm", b"Do"], keep);
    assert_eq!(full.len(), 10, "{full:?}");
    // The walk hands an inline image over without its samples, with the
    // dictionary entries that decide where it ends.
    let full: Vec<Operator> = full
        .into_iter()
        .map(|op| match op {
            Operator::InlineImage { dict, .. } => Operator::InlineImage {
                dict: Box::new(
                    dict.into_iter()
                        .filter(|(k, _)| inline_image_key_decides_end(k))
                        .collect(),
                ),
                data: Vec::new(),
            },
            op => op,
        })
        .collect();
    assert_eq!(lean, full);
}

/// An inline image is skipped where the full parser ends it, for every
/// spelling the parser's own inline-image tests use: the skip and the
/// parse read the same bytes.
#[test]
fn test_skipping_an_inline_image_ends_where_parsing_it_does() {
    let streams: &[&[u8]] = &[
        b" /W 2 /H 1 /BPC 8 /CS /G ID ab EI Q",
        b" /Width 2 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray ID \nab\nEI Q",
        b" /W 1 /H 1 /BPC 8 /CS /G /F /AHx ID 7F> EI Q",
        b" /W 2 /H 2 /IM true ID \x80\x40 EI Q",
        b" /W 4 /H 1 /BPC 8 /CS /RGB /F [/Fl] ID xxxxxx EI Q",
        b" /W 3 /H 1 /BPC 8 /CS /CS1 ID  abc EI Q",
        b" /W 2 /H 1 /BPC 8 /CS /G ID a EIb EI Q",
        b" /W 2 /H 1 /BPC 8 /CS /G ID abcdef",
        // A key and its abbreviation both given, either order.
        b" /W 20 /H 1 /BPC 8 /CS /G /Width 2 ID ab EI Q",
        b" /Width 2 /W 20 /H 1 /BPC 8 /CS /G ID ab EI Q",
        b" /W 2 /H 1 /BPC 1 /BitsPerComponent 8 /CS /G ID ab EI Q",
        // A null abbreviation beside its full key.
        b" /W 1 /H 1 /BPC 8 /CS /G /F null /Filter /AHx ID 7F> EI Q",
        b" /W 1 /H 1 /BPC 8 /CS /G /F /AHx /Filter null ID 7F> EI Q",
        // Keys the end does not read, the skip keeps none of them.
        b" /W 2 /H 1 /BPC 8 /CS /G /D [1 0] /I true ID ab EI Q",
        b" /W 2 /H 1 /BPC 8 /CS /G /F /Fl /DP << /Predictor 1 /Columns 2 >> ID xy EI Q",
        b" /W 2 /H 1 /BPC 8 /CS /G /Intent /Perceptual /L 2 ID ab EI Q",
    ];
    for stream in streams {
        let parsed = parse_inline_image(stream).map(|(rest, _)| rest.len());
        let skipped = skip_inline_image(stream).map(|(rest, ())| rest.len());
        assert_eq!(
            parsed.as_ref().ok(),
            skipped.as_ref().ok(),
            "{:?}",
            String::from_utf8_lossy(stream)
        );
        // Every stream but the one whose samples never end is an image
        // the parser reads: the two agree on where it ends, not only
        // in failing.
        if !stream.ends_with(b"abcdef") {
            assert!(parsed.is_ok(), "{:?}", String::from_utf8_lossy(stream));
        }
    }
}

/// Streams assembled at random from well-formed and malformed pieces —
/// unbalanced strings, arrays and dictionaries, stray delimiters,
/// comments, inline images — read the same both ways.
#[test]
fn test_wanted_operators_agree_with_the_full_parser_on_random_streams() {
    const PIECES: &[&[u8]] = &[
        b"q ",
        b"Q ",
        b"1 0 0 1 5 5 cm ",
        b"/P BMC ",
        b"/S <</MCID 1>> BDC ",
        b"EMC ",
        b"(a) Tj ",
        b"[(b) 5 (c)] TJ ",
        b"(d) ' ",
        b"1 2 (e) \" ",
        b"/F0 Do ",
        b"BT ",
        b"ET ",
        b"(",
        b")",
        b"[",
        b"]",
        b"<<",
        b">>",
        b"<41",
        b">",
        b"{",
        b"}",
        b"/",
        b"%x\n",
        b"\\",
        b"\x00",
        b"\xff",
        b"1 ",
        b"-.5 ",
        b"true ",
        b"null ",
        b"R ",
        b"re ",
        b"BI /W 1 /H 1 /BPC 8 /CS /G ID \x01 EI ",
        b"BI ",
        b"ID ",
        b"EI ",
        b"Tj ",
        b"Do ",
    ];
    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..3000 {
        let n = (next() % 24) as usize;
        let mut data = Vec::new();
        for _ in 0..n {
            data.extend_from_slice(PIECES[(next() % PIECES.len() as u64) as usize]);
        }
        let (full, lean) = both_readings(&data, TEXT_NAMES, text_and_marks);
        assert_eq!(lean, full, "{:?}", String::from_utf8_lossy(&data));
    }
}

/// A malformed run of operands before a wanted operator is recovered
/// from as the full parser recovers, so the operator still comes out.
#[test]
fn test_a_wanted_operator_after_unreadable_operands_is_still_read() {
    let data = b"1 2 } ) (kept) Tj \x80\x81 /Name >> (also) Tj [ (open) Tj";
    let (full, lean) = both_readings(data, TEXT_NAMES, text_and_marks);
    assert_eq!(lean, full);
}

/// Where each of very many strings, arrays and dictionaries has no end, the end is looked
/// for once.
#[test]
fn test_operands_without_an_end_are_walked_in_linear_time() {
    for unended in ["<g ", "<< ) ", "[ ) ", "<<<g "] {
        let took = |count: usize| {
            let data = unended.repeat(count);
            let start = crate::test_clock::thread_cpu();
            for_each_wanted_operator(data.as_bytes(), |_| false, |_| {});
            crate::test_clock::thread_cpu().saturating_sub(start)
        };
        let (some, many) = (took(20_000), took(160_000));
        assert!(many < some * 32, "{unended}: {some:?} for an eighth, {many:?} for all");
    }
}
