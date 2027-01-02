//! An image drawn again and again costs little for each draw.

use super::*;
use crate::document::PdfDocument;
use std::sync::Arc;

/// A page that has `resources` and draws `content`, with `objects` from 5 on.
fn page(resources: &str, content: &str, objects: &[Vec<u8>]) -> PdfDocument {
    let mut all = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 99 99] /Contents 4 0 R \
             /Resources << {resources} >> >>"
        )
        .into_bytes(),
        stream("", content.as_bytes()),
    ];
    all.extend_from_slice(objects);
    let mut bytes = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (index, object) in all.iter().enumerate() {
        offsets.push(bytes.len());
        bytes.extend_from_slice(format!("{} 0 obj\n", index + 1).as_bytes());
        bytes.extend_from_slice(object);
        bytes.extend_from_slice(b"\nendobj\n");
    }
    let start = bytes.len();
    let size = all.len() + 1;
    bytes.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for offset in offsets {
        bytes.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    bytes.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(bytes).expect("document")
}

fn stream(entries: &str, data: &[u8]) -> Vec<u8> {
    let mut object = format!("<< {entries} /Length {} >>\nstream\n", data.len()).into_bytes();
    object.extend_from_slice(data);
    object.extend_from_slice(b"\nendstream");
    object
}

fn image(entries: &str, side: usize, components: usize) -> Vec<u8> {
    let entries = format!(
        "/Type /XObject /Subtype /Image /Width {side} /Height {side} /BitsPerComponent 8 {entries}"
    );
    stream(&entries, &vec![7; side * side * components])
}

/// An RGB profile that is a header of its own size, with `after` behind it.
fn profile(after: usize) -> Vec<u8> {
    let mut profile = vec![0; 128 + after];
    profile[..4].copy_from_slice(&128_u32.to_be_bytes());
    profile[12..16].copy_from_slice(b"mntr");
    profile[16..20].copy_from_slice(b"RGB ");
    profile[36..40].copy_from_slice(b"acsp");
    profile
}

/// The colour spaces of a page or form are read once, and its images share them.
#[test]
fn test_the_images_of_a_page_share_its_colour_spaces() {
    let inline = "q 9 0 0 9 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /S ID a EI Q";
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 9 9]";
    let doc = page(
        "/ColorSpace << /S /DeviceGray >> /XObject << /I 5 0 R /F 6 0 R /G 7 0 R >>",
        &format!("/I Do /I Do {inline} /F Do /G Do /G Do"),
        &[
            image("/ColorSpace /S", 2, 1),
            stream(form, b"/I Do"),
            stream(
                &format!(
                    "{form} /Resources << /ColorSpace << /S /DeviceRGB >> /XObject << /I 5 0 R >> >>"
                ),
                format!("/I Do {inline}").as_bytes(),
            ),
        ],
    );
    let handles = doc.page_image_handles(0).expect("handles");
    let of_page = &handles[0].color_space_resources;
    let of_form = &handles[4].color_space_resources;
    let seen: Vec<(ColorSpace, bool, bool)> = handles
        .iter()
        .map(|handle| {
            let spaces = &handle.color_space_resources;
            (handle.color_space, Arc::ptr_eq(spaces, of_page), Arc::ptr_eq(spaces, of_form))
        })
        .collect();
    let page = (ColorSpace::DeviceGray, true, false);
    let form = (ColorSpace::DeviceRGB, false, true);
    // The form without resources has no image by the name: it is given the page's (§7.8.3).
    assert_eq!(seen, [page, page, page, page, form, form, form, form]);
}

/// A handle holds no more of an image's dictionary than an image can use.
#[test]
fn test_a_handle_holds_little_of_what_the_dictionary_states() {
    let long = "x".repeat(5000);
    let doc = page(
        "/XObject << /I 5 0 R /J 6 0 R /K 7 0 R >>",
        "/I Do /J Do /K Do",
        &[
            image(&format!("/ColorSpace /DeviceGray /Filter /{long}"), 2, 1),
            image(&format!("/ColorSpace /DeviceGray /Filter [{}]", "/Fl ".repeat(5000)), 2, 1),
            image(&format!("/ColorSpace /DeviceGray /Decode [{}]", "0 1 ".repeat(5000)), 2, 1),
        ],
    );
    let handles = doc.page_image_handles(0).expect("handles");
    assert_eq!(handles[0].filter_chain, [PdfFilter::from_name(&long[..127])]);
    assert_eq!(handles[1].filter_chain, vec![PdfFilter::from_name("Fl"); 17]);
    assert_eq!(handles[2].decode_array, Some([0.0, 1.0].repeat(32)));
}

/// Images of a form have as much of its name as tells it from others.
#[test]
fn test_the_images_of_a_form_hold_no_endless_name() {
    let long = "x".repeat(5000);
    let doc = page(
        &format!("/XObject << /{long} 6 0 R >>"),
        &format!("/{long} Do"),
        &[
            image("/ColorSpace /DeviceGray", 2, 1),
            stream(
                "/Type /XObject /Subtype /Form /BBox [0 0 9 9] \
                 /Resources << /XObject << /I 5 0 R >> >>",
                b"/I Do /I Do",
            ),
        ],
    );
    let handles = doc.page_image_handles(0).expect("handles");
    let names: Vec<Option<&str>> = handles.iter().map(|h| h.xobject_name.as_deref()).collect();
    assert_eq!(names, [Some(&long[..4096]); 2]);
}

/// Images of one profile share it, whichever stream has it, and it ends where it says.
#[test]
fn test_images_share_the_profile_of_their_colour_space() {
    let doc = page(
        "/XObject << /I 5 0 R /J 6 0 R /K 7 0 R >>",
        "/I Do /I Do /J Do /K Do",
        &[
            image("/ColorSpace [/ICCBased 8 0 R]", 32, 3),
            image("/ColorSpace [/ICCBased 9 0 R]", 32, 3),
            image("/ColorSpace [/Indexed [/ICCBased 8 0 R] 9 <0102030405060708090a0b0c>]", 32, 1),
            stream("/N 3", &profile(0)),
            stream("/N 3", &profile(4000)),
        ],
    );
    let images = doc.extract_images(0).expect("images");
    let profiles: Vec<_> = images.iter().map(|image| image.icc_profile()).collect();
    assert_eq!(profiles.len(), 4);
    let first = profiles[0].expect("profile");
    assert_eq!(first.bytes(), profile(0));
    assert!(profiles
        .iter()
        .all(|one| one.is_some_and(|one| Arc::ptr_eq(one, first))));
}
