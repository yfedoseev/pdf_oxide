//! A run that ends in a space drawn for a skipped `TJ` offset does not pull
//! a subscript or a symbol of another size into itself.
//!
//! Behind a space the extractor draws for a skipped `TJ` offset, a run may be
//! overlapped by up to a quarter em rather than half a point: a bold heading
//! whose word kerns are narrower than a nominal space puts the next word's
//! start inside that space, and without the allowance its words never merged
//!. The allowance was granted to any following run. On a line of
//! mathematics the run after the space is a superscript, a subscript or an
//! operator in another size and on another baseline, and it was merged too:
//! `τi2 + sℓ−1` came out as `τi2+ sℓ−1`, the space before `+` lost, where the
//! page and pdftotext read `τi2 + sℓ−1`.
//!
//! The line is rebuilt from a paper's page with its own text operators and
//! the advance widths of its fonts (Computer Modern metrics), in non-embedded
//! fonts with a `ToUnicode` for the codes it shows.

use pdf_oxide::PdfDocument;

/// The line's text operators, positioned by relative `Td` from its first
/// glyph, exactly as the page writes them.
const LINE: &str = r#"/F27 10.9091 Tf [(k)]TJ/F24 10.9091 Tf 9.378 0 Td [(if)]TJ/F27 10.9091 Tf 9.718 0 Td [(j)]TJ/F30 10.9091 Tf 8.147 0 Td [(62)-278(f)]TJ/F27 10.9091 Tf 15.758 0 Td [(\034)]TJ/F38 7.9701 Tf 6.004 3.959 Td [(2)]TJ/F41 7.9701 Tf -1.235 -7.014 Td [(i)]TJ/F27 10.9091 Tf 5.967 3.055 Td [(;)-167(\034)]TJ/F38 7.9701 Tf 10.852 3.959 Td [(2)]TJ/F41 7.9701 Tf -1.235 -7.014 Td [(i)]TJ/F24 10.9091 Tf 7.829 3.055 Td [(+)]TJ/F27 10.9091 Tf 10.346 0 Td [(s)]TJ/F41 7.9701 Tf 5.113 3.959 Td [(`)]TJ/F44 7.9701 Tf 3.459 0 Td [(\000)]TJ/F38 7.9701 Tf 6.587 0 Td [(1)]TJ/F27 10.9091 Tf 4.732 -3.959 Td [(;)-167(\034)]TJ/F38 7.9701 Tf 10.853 3.959 Td [(2)]TJ/F41 7.9701 Tf -1.235 -7.014 Td [(i)]TJ/F24 10.9091 Tf 7.828 3.055 Td [(+)]TJ/F27 10.9091 Tf 10.346 0 Td [(s)]TJ/F41 7.9701 Tf 5.113 3.959 Td [(`)]TJ/F44 7.9701 Tf 3.46 0 Td [(\000)]TJ/F38 7.9701 Tf 6.586 0 Td [(1)]TJ/F30 10.9091 Tf 6.594 -3.959 Td [(\000)]TJ/F27 10.9091 Tf 10.345 0 Td [(s;)-167(\034)]TJ/F38 7.9701 Tf 15.966 3.959 Td [(2)]TJ/F41 7.9701 Tf -1.235 -7.014 Td [(i)]TJ/F24 10.9091 Tf 7.829 3.055 Td [(+)]TJ/F27 10.9091 Tf 10.346 0 Td [(s)]TJ/F41 7.9701 Tf 5.113 3.959 Td [(`)]TJ/F44 7.9701 Tf 3.459 0 Td [(\000)]TJ/F38 7.9701 Tf 6.587 0 Td [(1)]TJ/F30 10.9091 Tf 6.593 -3.959 Td [(\000)]TJ/F24 10.9091 Tf 10.346 0 Td [(2)]TJ/F27 10.9091 Tf 5.455 0 Td [(s;)-167(\034)]TJ/F38 7.9701 Tf 15.966 3.959 Td [(2)]TJ/F41 7.9701 Tf -1.235 -7.014 Td [(i)]TJ/F24 10.9091 Tf 7.828 3.055 Td [(+)-171(2)]TJ/F27 10.9091 Tf 15.8 0 Td [(s)]TJ/F41 7.9701 Tf 5.114 3.959 Td [(`)]TJ/F44 7.9701 Tf 3.459 0 Td [(\000)]TJ/F38 7.9701 Tf 6.587 0 Td [(1)]TJ/F30 10.9091 Tf 6.593 -3.959 Td [(\000)]TJ/F24 10.9091 Tf "#;

/// `(resource name, /FirstChar, /Widths, code → Unicode)` for each font.
#[allow(clippy::type_complexity)]
const FONTS: &[(&str, u32, &[u32], &[(u8, char)])] = &[
    (
        "F24",
        2,
        &[
            777, 694, 666, 750, 722, 777, 722, 777, 722, 583, 555, 555, 833, 833, 277, 305, 500,
            500, 500, 500, 500, 750, 444, 500, 722, 777, 500, 902, 1013, 777, 277, 277, 500, 833,
            500, 833, 777, 277, 388, 388, 500, 777, 277, 333, 277, 500, 500, 500, 500, 500, 500,
            500, 500, 500, 500, 500, 277, 277, 277, 777, 472, 472, 777, 750, 708, 722, 763, 680,
            652, 784, 750, 361, 513, 777, 625, 916, 750, 777, 680, 777, 736, 555, 722, 750, 750,
            1027, 750, 750, 611, 277, 500, 277, 500, 277, 277, 500, 555, 444, 555, 444, 305, 500,
            555, 277, 305, 527, 277, 833, 555, 500, 555, 527, 391, 394, 388, 555, 527, 722, 527,
            527, 444, 500,
        ],
        &[(0x69, 'i'), (0x66, 'f'), (0x2B, '+'), (0x32, '2')],
    ),
    (
        "F27",
        14,
        &[
            444, 405, 437, 496, 469, 353, 576, 583, 602, 494, 437, 570, 517, 571, 437, 540, 595,
            625, 651, 622, 466, 591, 828, 517, 362, 654, 1000, 1000, 1000, 1000, 277, 277, 500,
            500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 277, 277, 777, 500, 777, 500,
            530, 750, 758, 714, 827, 738, 643, 786, 831, 439, 554, 849, 680, 970, 803, 762, 642,
            790, 759, 613, 584, 682, 583, 944, 828, 580, 682, 388, 388, 388, 1000, 1000, 416, 528,
            429, 432, 520, 465, 489, 477, 576, 344, 411, 520, 298, 878, 600, 484, 503, 446, 451,
            468, 361, 572, 484, 715, 571, 490, 465,
        ],
        &[
            (0x6B, 'k'),
            (0x6A, 'j'),
            (0x1C, '\u{3c4}'),
            (0x3B, ','),
            (0x73, 's'),
        ],
    ),
    (
        "F30",
        0,
        &[
            777, 277, 777, 500, 777, 500, 777, 777, 777, 777, 777, 777, 777, 1000, 500, 500, 777,
            777, 777, 777, 777, 777, 777, 777, 777, 777, 777, 777, 1000, 1000, 777, 777, 1000,
            1000, 500, 500, 1000, 1000, 1000, 777, 1000, 1000, 611, 611, 1000, 1000, 1000, 777,
            275, 1000, 666, 666, 888, 888, 0, 0, 555, 555, 666, 500, 722, 722, 777, 777, 611, 798,
            656, 526, 771, 527, 718, 594, 844, 544, 677, 762, 689, 1200, 820, 796, 695, 816, 847,
            605, 544, 625, 612, 987, 713, 668, 724, 666, 666, 666, 666, 666, 611, 611, 444, 444,
            444, 444, 500, 500, 388, 388, 277, 500, 500, 611, 500,
        ],
        &[
            (0x36, '\u{338}'),
            (0x32, '\u{2208}'),
            (0x66, '{'),
            (0x00, '\u{2212}'),
            (0x67, '}'),
        ],
    ),
    (
        "F38",
        40,
        &[
            413, 413, 531, 826, 295, 354, 295, 531, 531, 531, 531, 531, 531, 531, 531, 531, 531,
            531, 295, 295, 295, 826, 501, 501, 826, 795, 752, 767, 811, 722, 693, 833, 795, 382,
            545, 825, 663, 972, 795, 826, 722, 826, 781, 590, 767, 795, 795, 1091, 795, 795, 649,
            295, 531, 295, 531, 295, 295, 531, 590, 472, 590, 472, 324, 531, 590, 295, 324, 560,
            295, 885, 590,
        ],
        &[(0x32, '2'), (0x31, '1')],
    ),
    (
        "F41",
        28,
        &[
            471, 576, 631, 659, 694, 660, 490, 632, 882, 544, 388, 692, 1062, 1062, 1062, 1062,
            295, 295, 531, 531, 531, 531, 531, 531, 531, 531, 531, 531, 531, 531, 295, 295, 826,
            531, 826, 531, 559, 795, 801, 757, 871, 778, 672, 827, 872, 460, 580, 896, 722, 1020,
            843, 806, 673, 835, 800, 646, 618, 718, 618, 1002, 873, 615, 720, 413, 413, 413, 1062,
            1062, 434, 564, 454, 460, 546, 492, 510, 505, 612, 361, 429, 553, 317, 939, 644, 513,
            534, 474, 479, 491, 383, 615, 517, 762,
        ],
        &[(0x69, 'i'), (0x60, '\u{2113}')],
    ),
    (
        "F44",
        0,
        &[
            826, 295, 826, 531, 826, 531, 826, 826, 826, 826, 826, 826, 826, 1062, 531, 531, 826,
            826, 826, 826, 826, 826, 826, 826, 826, 826, 826, 826, 1062, 1062, 826, 826, 1062,
            1062, 531, 531, 1062, 1062, 1062, 826, 1062, 1062, 649, 649, 1062, 1062, 1062, 826,
            288, 1062, 708,
        ],
        &[(0x00, '\u{2212}')],
    ),
];

fn page() -> Vec<u8> {
    let content = format!("BT 1 0 0 1 252.39 209.16 Tm {LINE} ET\n");
    let mut objects: Vec<String> = vec![String::new(); 4];
    let mut font_entries = String::new();
    for (name, first, widths, codes) in FONTS {
        let bfchars: String = codes
            .iter()
            .map(|(code, ch)| {
                let utf16: String = ch
                    .encode_utf16(&mut [0; 2])
                    .iter()
                    .map(|u| format!("{u:04X}"))
                    .collect();
                format!("<{code:02X}> <{utf16}> ")
            })
            .collect();
        let cmap = format!(
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /T def \
             /CMapType 2 def 1 begincodespacerange <00><FF> endcodespacerange {} beginbfchar \
             {bfchars}endbfchar endcmap CMapName currentdict /CMap defineresource pop end end",
            codes.len()
        );
        objects.push(format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()));
        let cmap_id = objects.len();
        let w: String = widths.iter().map(|w| format!("{w} ")).collect();
        objects.push(format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /FirstChar {first} \
             /LastChar {} /Widths [{w}] /ToUnicode {cmap_id} 0 R >>",
            *first as usize + widths.len() - 1
        ));
        font_entries.push_str(&format!("/{name} {} 0 R ", objects.len()));
    }
    objects[0] = "<< /Type /Catalog /Pages 2 0 R >>".to_string();
    objects[1] = "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string();
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << {font_entries}>> >> >>"
    );
    objects[3] = format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len());
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_a_run_ending_in_a_skipped_offset_space_keeps_a_smaller_run_apart() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(
        text.contains("\u{3c4}i2 + s\u{2113}\u{2212}1"),
        "the space before `+` was lost to a merge across sizes: {text:?}"
    );
}
