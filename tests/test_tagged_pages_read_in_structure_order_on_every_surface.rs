//! A tagged page reads in the order of its structure tree on every surface:
//! a label column and a value column grouped in rows read row by row, and
//! content the tree does not claim reads by column under it.

mod tagged_pdf_support;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::document::ReadingOrder;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc, Obj};

fn rows_in_order(out: &str, rows: usize) -> Result<(), String> {
    let mut from = 0;
    for r in 1..=rows {
        for part in [format!("Label{r}"), format!("Value{r}")] {
            match out[from..].find(&part) {
                Some(i) => from += i + part.len(),
                None => return Err(format!("{part} is missing or out of order: {out:?}")),
            }
        }
    }
    Ok(())
}

/// Six rows; labels drawn first (MCIDs 0..6), values second (MCIDs 6..12).
/// `row_tag`/`label_tag`/`value_tag` name the grouping elements.
fn label_value_rows(group: &str, row_tag: &str, label_tag: &str, value_tag: &str) -> Vec<u8> {
    let mut content = String::from("BT /F1 12 Tf\n");
    for r in 0..6 {
        content.push_str(&format!(
            "/{label_tag} <</MCID {r}>> BDC 1 0 0 1 72 {} Tm (Label{}) Tj EMC\n",
            700 - 24 * r,
            r + 1
        ));
    }
    for r in 0..6 {
        content.push_str(&format!(
            "/{value_tag} <</MCID {}>> BDC 1 0 0 1 300 {} Tm (Value{}) Tj EMC\n",
            6 + r,
            700 - 24 * r,
            r + 1
        ));
    }
    content.push_str("ET\n");
    let mut objects: Vec<Obj> = Vec::new();
    let rows: Vec<String> = (0..6).map(|r| format!("{} 0 R", 9 + r)).collect();
    objects.push((
        8,
        format!("<< /Type /StructElem /S /{group} /P 7 0 R /K [{}] >>", rows.join(" ")),
    ));
    for r in 0..6 {
        let (l, v) = (15 + r, 21 + r);
        objects.push((
            9 + r,
            format!("<< /Type /StructElem /S /{row_tag} /P 8 0 R /K [{l} 0 R {v} 0 R] >>"),
        ));
        objects.push((
            l,
            format!("<< /Type /StructElem /S /{label_tag} /P {} 0 R /Pg 3 0 R /K {r} >>", 9 + r),
        ));
        objects.push((
            v,
            format!(
                "<< /Type /StructElem /S /{value_tag} /P {} 0 R /Pg 3 0 R /K {} >>",
                9 + r,
                6 + r
            ),
        ));
    }
    build(&Doc {
        content: &content,
        root: "/K [8 0 R]",
        objects,
        ..Doc::default()
    })
}

fn check_every_surface(pdf: Vec<u8>) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let with = ConversionOptions::default();
    let without = ConversionOptions {
        extract_tables: false,
        ..ConversionOptions::default()
    };
    let spans: String = doc
        .extract_spans_with_reading_order(0, ReadingOrder::Structure)
        .unwrap()
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    for (what, out) in [
        ("extract_text", doc.extract_text(0).unwrap()),
        ("text", doc.to_plain_text(0, &with).unwrap()),
        ("markdown", doc.to_markdown(0, &with).unwrap()),
        ("markdown without tables", doc.to_markdown(0, &without).unwrap()),
        ("html", doc.to_html(0, &with).unwrap()),
        ("structure spans", spans),
    ] {
        if let Err(e) = rows_in_order(&out, 6) {
            panic!("{what}: {e}");
        }
    }
}

#[test]
fn test_label_and_value_cells_of_a_tagged_table_read_row_by_row_on_every_surface() {
    check_every_surface(label_value_rows("Table", "TR", "TD", "TD"));
}

#[test]
fn test_label_and_value_of_tagged_list_items_read_row_by_row_on_every_surface() {
    check_every_surface(label_value_rows("L", "LI", "Lbl", "LBody"));
}

// ---- content the tree does not claim ---------------------------------------

#[test]
fn test_unmarked_columns_under_a_tagged_heading_read_column_by_column() {
    let mut content = String::from(
        "BT /F1 16 Tf\n/H1 <</MCID 0>> BDC 1 0 0 1 72 740 Tm (Tagged Heading) Tj EMC\nET\nBT /F1 11 Tf\n",
    );
    for n in 0..8 {
        content.push_str(&format!("1 0 0 1 72 {} Tm (LeftColumn line {n}) Tj\n", 690 - 16 * n));
    }
    for n in 0..8 {
        content.push_str(&format!("1 0 0 1 330 {} Tm (RightColumn line {n}) Tj\n", 690 - 16 * n));
    }
    content.push_str("ET\n");
    let pdf = build(&Doc {
        content: &content,
        root: "/K [8 0 R]",
        objects: vec![(8, "<< /Type /StructElem /S /H1 /P 7 0 R /Pg 3 0 R /K 0 >>".into())],
        ..Doc::default()
    });
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    for (what, out) in [
        ("extract_text", doc.extract_text(0).unwrap()),
        ("text", doc.to_plain_text(0, &opts).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let needles = [
            "Tagged Heading",
            "LeftColumn line 0",
            "LeftColumn line 7",
            "RightColumn line 0",
            "RightColumn line 7",
        ];
        let mut from = 0;
        for n in needles {
            match out[from..].find(n) {
                Some(i) => from += i + n.len(),
                None => panic!("{what}: {n:?} missing or out of order: {out:?}"),
            }
        }
    }
}

#[test]
fn test_a_field_value_is_read_where_its_form_element_stands() {
    let content = "BT /F1 12 Tf\n\
        /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (First paragraph.) Tj EMC\n\
        /P <</MCID 1>> BDC 1 0 0 1 72 500 Tm (Last paragraph.) Tj EMC\nET\n";
    let pdf = build(&Doc {
        content,
        page_extra: "/Annots [11 0 R]",
        root: "/K [8 0 R 9 0 R 10 0 R]",
        objects: vec![
            (8, "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 0 >>".into()),
            (
                9,
                "<< /Type /StructElem /S /Form /P 7 0 R /Pg 3 0 R \
                 /K << /Type /OBJR /Obj 11 0 R /Pg 3 0 R >> >>"
                    .into(),
            ),
            (10, "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 1 >>".into()),
            (
                11,
                "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f1) /V (Entered value) \
                 /Rect [72 600 300 620] /P 3 0 R >>"
                    .into(),
            ),
        ],
        ..Doc::default()
    });
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    for (what, out) in [
        ("extract_text", doc.extract_text(0).unwrap()),
        ("text", doc.to_plain_text(0, &opts).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let mut from = 0;
        for n in ["First paragraph.", "Entered value", "Last paragraph."] {
            match out[from..].find(n) {
                Some(i) => from += i + n.len(),
                None => panic!("{what}: the field value belongs between the paragraphs: {out:?}"),
            }
        }
    }
}
