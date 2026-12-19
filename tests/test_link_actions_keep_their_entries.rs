//! Link actions keep their entries, not only their type name.
//!
//! ISO 32000-1 §12.6.4, Table 198, defines eighteen action types. The
//! annotation reader kept a structured value for URI, GoTo and GoToR and
//! reduced every other action to its `/S` name, so a JavaScript action lost
//! its script, a Named action its name, a SubmitForm its URL and fields, and
//! a GoToE its target path.

use pdf_oxide::annotations::{ActionTarget, EmbeddedTarget, LinkAction};
use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

const ACTIONS: [&str; 10] = [
    "<< /S /JavaScript /JS (app.alert\\(\"hi\"\\)) >>",
    "<< /S /GoToE /D [0 /Fit] /T << /R /C /N (embedded.pdf) /T << /R /C /N (inner.pdf) >> >> >>",
    "<< /S /Named /N /NextPage >>",
    "<< /S /SubmitForm /F << /FS /URL /F (https://example.com/submit) >> \
     /Fields [(name) 20 0 R] /Flags 4 >>",
    "<< /S /ResetForm /Fields [(name)] /Flags 1 >>",
    "<< /S /Hide /T [(name) 20 0 R] /H false >>",
    "<< /S /SetOCGState /State [/OFF 21 0 R /Toggle 22 0 R 23 0 R] /PreserveRB false >>",
    "<< /S /Launch /F (tool.exe) >>",
    "<< /S /Thread /D 1 /B 0 >>",
    "<< /S /JavaScript /JS 24 0 R >>",
];

fn document() -> Vec<u8> {
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
    ];
    let annots: Vec<String> = (0..ACTIONS.len())
        .map(|i| format!("{} 0 R", 4 + i))
        .collect();
    objects.push(format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{}] >>",
        annots.join(" ")
    ));
    for (i, action) in ACTIONS.iter().enumerate() {
        let y = 700 - 20 * i;
        objects.push(format!(
            "<< /Type /Annot /Subtype /Link /Rect [72 {y} 200 {}] /A {action} >>",
            y + 10
        ));
    }
    // Objects 14..=19 are unused placeholders, 20..=23 the named targets.
    while objects.len() < 19 {
        objects.push("null".to_string());
    }
    objects.push("<< /FT /Tx /T (other) >>".to_string());
    for name in ["A", "B", "C"] {
        objects.push(format!("<< /Type /OCG /Name ({name}) >>"));
    }
    let script = "this.print();";
    objects.push(format!("<< /Length {} >>\nstream\n{script}\nendstream", script.len()));

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_every_table_198_action_keeps_its_entries() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    let actions: Vec<LinkAction> = annots.into_iter().map(|a| a.action.unwrap()).collect();
    let field = ActionTarget::Object(ObjectRef::new(20, 0));
    let name = ActionTarget::Name("name".to_string());

    assert_eq!(actions[0], LinkAction::JavaScript("app.alert(\"hi\")".to_string()));
    let LinkAction::GoToEmbedded {
        file,
        destination,
        target,
    } = &actions[1]
    else {
        panic!("not a GoToE action: {:?}", actions[1]);
    };
    assert_eq!(file, &None);
    assert!(destination.is_some());
    let child = |n: &str| EmbeddedTarget {
        parent: false,
        name: Some(n.to_string()),
        page: None,
        annotation: None,
    };
    assert_eq!(target, &vec![child("embedded.pdf"), child("inner.pdf")]);
    assert_eq!(actions[2], LinkAction::Named("NextPage".to_string()));
    assert_eq!(
        actions[3],
        LinkAction::SubmitForm {
            url: Some("https://example.com/submit".to_string()),
            fields: vec![name.clone(), field.clone()],
            flags: 4,
        }
    );
    assert_eq!(
        actions[4],
        LinkAction::ResetForm {
            fields: vec![name.clone()],
            flags: 1,
        }
    );
    assert_eq!(
        actions[5],
        LinkAction::Hide {
            targets: vec![name, field],
            hide: false,
        }
    );
    assert_eq!(
        actions[6],
        LinkAction::SetOcgState {
            state: vec![
                ("OFF".to_string(), vec![ObjectRef::new(21, 0)]),
                ("Toggle".to_string(), vec![ObjectRef::new(22, 0), ObjectRef::new(23, 0)]),
            ],
            preserve_rb: false,
        }
    );
    assert_eq!(
        actions[7],
        LinkAction::Launch {
            file: Some("tool.exe".to_string()),
        }
    );
    assert_eq!(
        actions[8],
        LinkAction::Thread {
            file: None,
            thread: Some(ActionTarget::Index(1)),
            bead: Some(ActionTarget::Index(0)),
        }
    );
    assert_eq!(actions[9], LinkAction::JavaScript("this.print();".to_string()));
}
