//! The `EI` that ends an inline image is consumed whole.
//!
//! §8.9.7: an inline image runs from `ID` to the `EI` operator. The parser
//! found the whitespace before `EI` and resumed two bytes on — past the
//! whitespace and the `E` — so the `I` was read as an operator of its own,
//! one per inline image.

use pdf_oxide::content::operators::Operator;
use pdf_oxide::content::parse_content_stream;

#[test]
fn test_no_operator_follows_an_inline_image_but_the_next_one() {
    let ops = parse_content_stream(b"q BI /W 1 /H 1 /CS /G /BPC 8 ID \x80 EI Q").expect("parse");
    let names: Vec<String> = ops
        .iter()
        .map(|op| match op {
            Operator::InlineImage { .. } => "BI..EI".to_string(),
            Operator::Other { name, .. } => name.clone(),
            other => format!("{other:?}")
                .split([' ', '{', '('])
                .next()
                .unwrap_or("")
                .to_string(),
        })
        .collect();
    assert_eq!(names, ["SaveState", "BI..EI", "RestoreState"], "operators: {names:?}");
}
