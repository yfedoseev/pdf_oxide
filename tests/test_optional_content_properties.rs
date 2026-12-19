//! The document's optional content properties are readable.
//!
//! Table 100/101: /OCProperties lists the groups, a default configuration
//! /D, and alternate /Configs. A configuration carries its base state, ON,
//! OFF and Locked lists, the panel /Order (nested, optionally labelled), the
//! /ListMode, and radio-button groups /RBGroups. Only /D's BaseState, ON and
//! OFF were read, internally.

use pdf_oxide::optional_content::OcOrderItem;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [4 0 R 5 0 R 6 0 R] \
         /D << /Name (Default) /BaseState /ON /OFF [6 0 R] /Locked [4 0 R] \
         /Order [4 0 R [(Languages) 5 0 R 6 0 R]] /ListMode /VisiblePages \
         /RBGroups [[5 0 R 6 0 R]] >> \
         /Configs [<< /Name (Print) /BaseState /OFF /ON [4 0 R] /Intent /View >>] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
        "<< /Type /OCG /Name (Watermark) >>",
        "<< /Type /OCG /Name (English) /Intent /View >>",
        "<< /Type /OCG /Name (French) /Intent [/View /Design] >>",
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_groups_and_the_default_configuration_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let oc = doc.optional_content().unwrap().expect("/OCProperties");
    let names: Vec<&str> = oc.groups.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(names, ["Watermark", "English", "French"]);
    let visible: Vec<bool> = oc.groups.iter().map(|g| g.visible_by_default).collect();
    assert_eq!(visible, [true, true, false]);
    assert_eq!(oc.groups[2].intents, ["View", "Design"]);
    assert_eq!(oc.groups[0].intents, ["View"], "Table 98's default");

    let d = &oc.default_config;
    assert_eq!(d.name.as_deref(), Some("Default"));
    assert_eq!(d.base_state, "ON");
    assert_eq!(d.off, [oc.groups[2].id]);
    assert_eq!(d.locked, [oc.groups[0].id]);
    assert_eq!(d.list_mode, "VisiblePages");
    assert_eq!(d.rb_groups, [vec![oc.groups[1].id, oc.groups[2].id]]);
    match &d.order[..] {
        [OcOrderItem::Group(w), OcOrderItem::Labeled { label, items }] => {
            assert_eq!(*w, oc.groups[0].id);
            assert_eq!(label.as_deref(), Some("Languages"));
            assert_eq!(items.len(), 2);
        },
        other => panic!("order: {other:?}"),
    }
}

#[test]
fn test_alternate_configurations_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let oc = doc.optional_content().unwrap().unwrap();
    assert_eq!(oc.configs.len(), 1);
    let c = &oc.configs[0];
    assert_eq!(c.name.as_deref(), Some("Print"));
    assert_eq!(c.base_state, "OFF");
    assert_eq!(c.on, [oc.groups[0].id]);
    assert_eq!(c.list_mode, "AllPages", "Table 101's default");
}
