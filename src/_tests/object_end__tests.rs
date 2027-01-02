use super::*;

/// What is left of `body` up to its end, given line by line.
fn value_of(body: &str) -> &str {
    let mut end = ObjectEnd::new();
    let found = body
        .split_inclusive('\n')
        .find_map(|line| end.find_in(line.as_bytes()));
    &body[..match found {
        Some(found) => end.of_ended(body.as_bytes(), 0, found),
        None => end.of_unended(body.as_bytes(), 0),
    }]
}

#[test]
fn test_an_object_ends_at_the_keyword_only() {
    for value in [
        "<< /endobjStyle 1 /Widths [1 2] >>\n",
        "<< /A /endobj /B 2 >>\n",
        "<< /A (endobj\n6 0 obj) /B 2 >>\n",
        "<< /A (a\\)endobj) /B (\\\\) >>\n",
        "<< /A ((endobj)endobj) >>\n",
        "<< /A % endobj (\n /B 2 >>\n",
        "<< /A <</B<41>>>/C(endobj)>>",
        "null",
        "/fooendobj\n",
        "/endobj\n",
        "5 ",
        "<< /Length 9 >>\nstream\n(a <b /c %d\nendstream\n",
    ] {
        let body = format!("{value}endobj\n6 0 obj\n(next)\nendobj\n");
        assert_eq!(value_of(&body), value);
    }
}

#[test]
fn test_a_value_that_is_not_closed_ends_at_the_first_keyword() {
    for (body, value) in [
        ("<< /A (open endobj\n6 0 obj\n<< /B 1 >>\n", "<< /A (open "),
        ("<4142 endobj\n6 0 obj\n(x)\nendobj\n", "<4142 "),
        ("/DeviceRGBendobj\n6 0 obj\n(x)\nendobj\n", "/DeviceRGB"),
        ("/DeviceRGBendobj\n", "/DeviceRGB"),
        ("/DeviceRGBendobj\nxref\n0 5\n", "/DeviceRGB"),
        ("/DeviceRGBendobj\ntrailer\n<< >>\n", "/DeviceRGB"),
        ("/DeviceRGBendobj\nstartxref\n9\n", "/DeviceRGB"),
        // The parenthesis that closes the string is one of the next object.
        (
            "<< /A (a(b) >>\nendobj\n6 0 obj\n<< /Length 9 >>\nstream\n(x) Tj ) Q\nendstream\nendobj\n",
            "<< /A (a(b) >>\n",
        ),
        // What is too much at the end of a value is no sign of that.
        (
            "<< /A (see endobj) /B 2 >> >> endobj\n6 0 obj\n(x)\nendobj\n",
            "<< /A (see endobj) /B 2 >> >> ",
        ),
        ("(endobj)\n", "(endobj)\n"),
        ("(whole)\n", "(whole)\n"),
    ] {
        assert_eq!(value_of(body), value, "{body}");
    }
}

#[test]
fn test_a_keyword_in_a_comment_or_a_string_is_none() {
    for (line, expected) in [
        ("<< /A 1 >> stream\n", true),
        ("<< /A 1 >> % stream\n", false),
        ("<< /A ( stream\n", false),
        ("<< /A (x)\n", false),
    ] {
        let mut end = ObjectEnd::new();
        assert_eq!(end.find_in(line.as_bytes()), None);
        // The parenthesis that closes a string is still of it.
        assert_eq!(end.ends_in_tokens(), expected, "{line}");
    }
}
