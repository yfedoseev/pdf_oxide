//! The standard layout and PrintField attributes of a tagged PDF are queryable
//! as typed values with the specification's defaults and inheritance.

mod tagged_pdf_support;

use pdf_oxide::structure::layout_attributes::{
    CheckedState, Dimension, LayoutAttributes, Placement, PrintField, PrintFieldRole, TextAlign,
    TextDecoration, WritingMode,
};
use pdf_oxide::structure::StructType;
use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

#[test]
fn attributes_given_directly_or_through_a_class_resolve_with_inheritance() {
    let pdf = build(&Doc {
        content: "BT /F1 12 Tf /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (x) Tj EMC ET\n",
        root: "/K [8 0 R] /ClassMap << /Wide 20 0 R >>",
        objects: vec![
            (
                8,
                "<< /Type /StructElem /S /Sect /P 7 0 R /K [9 0 R 10 0 R] \
                 /A << /O /Layout /Placement /Block /WritingMode /RlTb /TextAlign /Justify \
                 /ColumnCount 2 /ColumnGap 14 /SpaceBefore 6 >> >>"
                    .into(),
            ),
            (
                9,
                "<< /Type /StructElem /S /P /P 8 0 R /Pg 3 0 R /K 0 /C /Wide \
                 /A << /O /Layout /TextDecorationType /Underline /BaselineShift 3 >> >>"
                    .into(),
            ),
            (
                10,
                "<< /Type /StructElem /S /Form /P 8 0 R \
                 /A << /O /PrintField /Role /cb /checked /on /Desc (Agree) >> >>"
                    .into(),
            ),
            (20, "<< /O /Layout /Width 150 /Height Auto /BBox [0 0 150 40] >>".into()),
        ],
        ..Doc::default()
    });
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let tree = doc.structure_tree().unwrap().unwrap();

    let mut seen = Vec::new();
    tree.walk_layouts(&mut |e, a| seen.push((e.struct_type.clone(), a.clone())));
    let section = &seen[0].1;
    assert_eq!(section.placement, Placement::Block);
    assert_eq!(section.column_count, 2);
    assert_eq!(section.column_gap, vec![14.0]);
    assert_eq!(section.space_before, 6.0);

    let para = &seen.iter().find(|(t, _)| *t == StructType::P).unwrap().1;
    // Inherited from the section.
    assert_eq!(para.writing_mode, WritingMode::RlTb);
    assert_eq!(para.text_align, TextAlign::Justify);
    // Not inherited.
    assert_eq!(para.placement, Placement::Inline);
    assert_eq!(para.space_before, 0.0);
    assert_eq!(para.column_count, 1);
    // Its own, directly and through the class.
    assert_eq!(para.text_decoration, TextDecoration::Underline);
    assert_eq!(para.baseline_shift, 3.0);
    assert_eq!(para.width, Dimension::Value(150.0));
    assert_eq!(para.height, Dimension::Auto);
    assert_eq!(para.bbox, Some([0.0, 0.0, 150.0, 40.0]));

    let form = tree
        .root_elements
        .iter()
        .flat_map(|r| r.children.iter())
        .find_map(|c| match c {
            pdf_oxide::structure::StructChild::StructElem(e)
                if e.struct_type == StructType::Form =>
            {
                Some(e)
            },
            _ => None,
        })
        .unwrap();
    let field = PrintField::of(form).unwrap();
    assert_eq!(field.role, Some(PrintFieldRole::CheckBox));
    assert_eq!(field.checked, CheckedState::On);
    assert_eq!(field.description.as_deref(), Some("Agree"));
    assert_eq!(LayoutAttributes::resolve(form, None).placement, Placement::Inline);
}
