//! One-page PDFs drawn by a stated content stream in fonts with no program:
//! each font is its widths and its ToUnicode map, so a test can set glyphs
//! exactly where a producer set them (every show with its full text matrix,
//! its text state and its `TJ` adjustments) and read them back as stated.
#![allow(dead_code)]

/// A font without a program. `glyphs` holds each code's advance in
/// thousandths of an em and the text it stands for. A `cid` font is a Type0
/// font over Identity-H (two-byte codes); otherwise a simple font (one-byte
/// codes) whose widths run from its lowest code to its highest.
pub struct Font {
    /// The resource name the stream selects it by (`/name size Tf`).
    pub name: &'static str,
    /// Its `/BaseFont`.
    pub face: &'static str,
    pub cid: bool,
    pub glyphs: &'static [(u32, f32, &'static str)],
    pub flags: u32,
    pub italic: f32,
    pub ascent: f32,
    pub descent: f32,
    pub cap: f32,
    pub bbox: [f32; 4],
}

fn utf16_hex(s: &str) -> String {
    s.encode_utf16().map(|u| format!("{u:04X}")).collect()
}

/// The PDF of one page of `media` size drawn by `stream` in `fonts`.
pub fn page(stream: &str, fonts: &[Font], media: [f32; 4]) -> Vec<u8> {
    build(stream, None, None, fonts, media)
}

/// [`page`] tagged: the stream's `n`th marked-content sequence (`/MCID n`)
/// is the `n`th `/Span` of one paragraph of a `Document`, with the
/// `/ActualText` `tags[n]` names (none: `None`).
pub fn tagged_page(
    stream: &str,
    tags: &[Option<&str>],
    fonts: &[Font],
    media: [f32; 4],
) -> Vec<u8> {
    build(stream, None, Some(tags), fonts, media)
}

/// [`page`] with a form XObject the stream may paint as `/Fm0 Do`: the
/// form is drawn by `form` in the same `fonts`, and its `/BBox` is `bbox`
/// (no `/Matrix`: form space is the space it is painted in).
pub fn page_with_form(
    stream: &str,
    form: &str,
    bbox: [f32; 4],
    fonts: &[Font],
    media: [f32; 4],
) -> Vec<u8> {
    build(stream, Some((form, bbox)), None, fonts, media)
}

fn build(
    stream: &str,
    form: Option<(&str, [f32; 4])>,
    tags: Option<&[Option<&str>]>,
    fonts: &[Font],
    media: [f32; 4],
) -> Vec<u8> {
    let mut objects: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        String::new(),
        format!("<< /Length {} >>\nstream\n{stream}endstream", stream.len()),
    ];
    let mut page_extra = "";
    if let Some(tags) = tags {
        let root = objects.len() + 1;
        let para = root + 2;
        let first = root + 3;
        let spans: String = (0..tags.len())
            .map(|i| format!("{} 0 R ", first + i))
            .collect();
        objects.push(format!(
            "<< /Type /StructTreeRoot /K [{} 0 R] /ParentTree {} 0 R >>",
            root + 1,
            first + tags.len()
        ));
        objects.push(format!("<< /Type /StructElem /S /Document /P {root} 0 R /K [{para} 0 R] >>"));
        objects.push(format!("<< /Type /StructElem /S /P /P {} 0 R /K [{spans}] >>", root + 1));
        for (i, tag) in tags.iter().enumerate() {
            let actual = tag
                .map(|t| format!(" /ActualText ({t})"))
                .unwrap_or_default();
            objects.push(format!(
                "<< /Type /StructElem /S /Span /P {para} 0 R /Pg 3 0 R /K {i}{actual} >>"
            ));
        }
        objects.push(format!("<< /Nums [0 [{spans}]] >>"));
        objects[0] = format!(
            "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot {root} 0 R >>"
        );
        page_extra = " /StructParents 0";
    }
    let mut resources = String::new();
    for f in fonts {
        let n = objects.len() + 1;
        resources.push_str(&format!("/{} {n} 0 R ", f.name));
        let digits = if f.cid { 4 } else { 2 };
        let mut glyphs: Vec<&(u32, f32, &str)> = f.glyphs.iter().collect();
        glyphs.sort_by_key(|g| g.0);
        let bf: String = glyphs
            .iter()
            .filter(|g| !g.2.is_empty())
            .map(|g| format!("<{:0w$X}> <{}>\n", g.0, utf16_hex(g.2), w = digits))
            .collect();
        let count = glyphs.iter().filter(|g| !g.2.is_empty()).count();
        let top = if f.cid { "FFFF" } else { "FF" };
        let low = if f.cid { "0000" } else { "00" };
        let cmap = format!(
            "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
             /CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n\
             1 begincodespacerange\n<{low}> <{top}>\nendcodespacerange\n\
             {count} beginbfchar\n{bf}endbfchar\nendcmap\n\
             CMapName currentdict /CMap defineresource pop\nend\nend"
        );
        let [b0, b1, b2, b3] = f.bbox;
        let descriptor = format!(
            "<< /Type /FontDescriptor /FontName /{} /Flags {} /FontBBox [{b0} {b1} {b2} {b3}] \
             /ItalicAngle {} /Ascent {} /Descent {} /CapHeight {} /StemV 80 >>",
            f.face, f.flags, f.italic, f.ascent, f.descent, f.cap
        );
        if f.cid {
            let w: String = glyphs
                .iter()
                .map(|g| format!("{} [{}] ", g.0, g.1))
                .collect();
            objects.push(format!(
                "<< /Type /Font /Subtype /Type0 /BaseFont /{} /Encoding /Identity-H \
                 /DescendantFonts [{} 0 R] /ToUnicode {} 0 R >>",
                f.face,
                n + 1,
                n + 2
            ));
            objects.push(format!(
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /{} \
                 /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
                 /FontDescriptor {} 0 R /DW 0 /W [{w}] >>",
                f.face,
                n + 3
            ));
        } else {
            let first = glyphs.first().map_or(32, |g| g.0);
            let last = glyphs.last().map_or(32, |g| g.0);
            let widths: String = (first..=last)
                .map(|c| {
                    let w = glyphs.iter().find(|g| g.0 == c).map_or(0.0, |g| g.1);
                    format!("{w} ")
                })
                .collect();
            objects.push(format!(
                "<< /Type /Font /Subtype /Type1 /BaseFont /{} /FirstChar {first} \
                 /LastChar {last} /Widths [{widths}] /ToUnicode {} 0 R /FontDescriptor {} 0 R >>",
                f.face,
                n + 2,
                n + 3
            ));
            objects.push("null".to_string());
        }
        objects.push(format!("<< /Length {} >>\nstream\n{cmap}\nendstream", cmap.len()));
        objects.push(descriptor);
    }
    // A one-pixel grey image the stream may paint as `/Im0 Do` where the
    // page drew a picture: its placement is the stream's `cm`.
    objects.push(
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Length 1 >>\nstream\nA\nendstream"
            .to_string(),
    );
    let image = objects.len();
    let mut xobjects = format!("/Im0 {image} 0 R");
    if let Some((body, [b0, b1, b2, b3])) = form {
        objects.push(format!(
            "<< /Type /XObject /Subtype /Form /BBox [{b0} {b1} {b2} {b3}] \
             /Resources << /Font << {resources}>> >> /Length {} >>\nstream\n{body}endstream",
            body.len()
        ));
        xobjects.push_str(&format!(" /Fm0 {} 0 R", objects.len()));
    }
    let [m0, m1, m2, m3] = media;
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [{m0} {m1} {m2} {m3}] /Contents 4 0 R{page_extra} \
         /Resources << /Font << {resources}>> /XObject << {xobjects} >> >> >>"
    );
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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
