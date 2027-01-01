//! A minimal TrueType font builder for glyph-selection tests.
//!
//! Each glyph is one filled box of its own width, so the ink a render leaves
//! tells which glyph was painted. The font carries the cmap subtables a test
//! asks for and a `post` table (format 2.0) naming every glyph, which covers
//! the selection paths of ISO 32000-1:2008 §9.6.6.4: (3,0) with or without
//! the 0xF000 offset, (1,0) through Mac OS Roman, (3,1) by Unicode, and glyph
//! names.
#![allow(dead_code)]

/// One glyph: its PostScript name and the width of its box in font units
/// (0 draws nothing).
#[derive(Clone, Copy, Debug)]
pub struct Glyph {
    pub name: &'static str,
    pub ink: i16,
}

/// A cmap subtable: (platform, encoding) and its code → glyph-index pairs.
/// (1,0) is written in format 0 (codes below 256), or in format 6 where a pair
/// has glyph 0, a gap of the trimmed table; the others in format 4.
#[derive(Clone, Debug)]
pub struct Subtable {
    pub platform: u16,
    pub encoding: u16,
    pub map: Vec<(u16, u16)>,
}

fn be16(v: u16) -> [u8; 2] {
    v.to_be_bytes()
}

fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// A filled box `width` units wide and 700 tall, starting at x = 50.
fn box_outline(width: i16) -> Vec<u8> {
    if width == 0 {
        return Vec::new();
    }
    let mut g = Vec::new();
    g.extend(be16(1)); // numberOfContours
    g.extend(be16(50)); // xMin
    g.extend(be16(0)); // yMin
    g.extend((50 + width).to_be_bytes()); // xMax
    g.extend(be16(700)); // yMax
    g.extend(be16(3)); // endPtsOfContours[0]
    g.extend(be16(0)); // instructionLength
    g.extend([0x01, 0x01, 0x01, 0x01]); // on-curve, two-byte deltas
    for dx in [50i16, width, 0, -width] {
        g.extend(dx.to_be_bytes());
    }
    for dy in [0i16, 0, 700, 0] {
        g.extend(dy.to_be_bytes());
    }
    g
}

fn format0(map: &[(u16, u16)]) -> Vec<u8> {
    let mut ids = [0u8; 256];
    for &(code, gid) in map {
        ids[usize::from(code)] = u8::try_from(gid).expect("format 0 holds glyph ids below 256");
    }
    let mut sub = Vec::new();
    sub.extend(be16(0)); // format
    sub.extend(be16(262)); // length
    sub.extend(be16(0)); // language
    sub.extend_from_slice(&ids);
    sub
}

/// Format 6, the codes from the first to the last of `map`, each with its glyph
/// or 0.
fn format6(map: &[(u16, u16)]) -> Vec<u8> {
    let codes = || map.iter().map(|&(code, _)| code);
    let (first, last) = (codes().min().unwrap(), codes().max().unwrap());
    let count = last - first + 1;
    let mut ids = vec![0; usize::from(count)];
    for &(code, gid) in map {
        ids[usize::from(code - first)] = gid;
    }
    [6, 10 + 2 * count, 0, first, count]
        .into_iter()
        .chain(ids)
        .flat_map(be16)
        .collect()
}

/// Format 4 with one segment per code (idDelta = gid − code) and the final
/// 0xFFFF segment.
fn format4(map: &[(u16, u16)]) -> Vec<u8> {
    let mut map = map.to_vec();
    map.sort_unstable();
    let seg_count = map.len() as u16 + 1;
    let entry_selector = 15 - seg_count.leading_zeros() as u16;
    let search_range = 2 * (1u16 << entry_selector);
    let mut ends = Vec::new();
    let mut starts = Vec::new();
    let mut deltas = Vec::new();
    for &(code, gid) in &map {
        ends.extend(be16(code));
        starts.extend(be16(code));
        deltas.extend(be16(gid.wrapping_sub(code)));
    }
    ends.extend(be16(0xFFFF));
    starts.extend(be16(0xFFFF));
    deltas.extend(be16(1));
    let mut sub = Vec::new();
    sub.extend(be16(4)); // format
    sub.extend(be16(16 + 8 * seg_count)); // length
    sub.extend(be16(0)); // language
    sub.extend(be16(seg_count * 2));
    sub.extend(be16(search_range));
    sub.extend(be16(entry_selector));
    sub.extend(be16(seg_count * 2 - search_range));
    sub.extend(ends);
    sub.extend(be16(0)); // reservedPad
    sub.extend(starts);
    sub.extend(deltas);
    sub.extend(std::iter::repeat_n(0u8, 2 * usize::from(seg_count))); // idRangeOffset
    sub
}

/// A glyph made of others: its index, and each part's glyph index and
/// horizontal offset.
pub type Composite<'a> = (usize, &'a [(u16, i16)]);

fn composite_outline(parts: &[(u16, i16)]) -> Vec<u8> {
    let mut g = Vec::new();
    g.extend((-1i16).to_be_bytes()); // numberOfContours: a composite
    g.extend([0u8; 4]); // xMin, yMin
    g.extend(be16(1000)); // xMax
    g.extend(be16(700)); // yMax
    for (k, &(glyph, x)) in parts.iter().enumerate() {
        // ARG_1_AND_2_ARE_WORDS | ARGS_ARE_XY_VALUES, then MORE_COMPONENTS.
        let more = if k + 1 < parts.len() { 0x0020 } else { 0 };
        g.extend(be16(0x0003 | more));
        g.extend(be16(glyph));
        g.extend(x.to_be_bytes());
        g.extend(be16(0));
    }
    g
}

/// The font: glyph 0 should be `.notdef`.
pub fn font(glyphs: &[Glyph], subtables: &[Subtable]) -> Vec<u8> {
    font_with_composites(glyphs, subtables, &[])
}

/// [`font`] with the outlines of some glyphs made of others.
pub fn font_with_composites(
    glyphs: &[Glyph],
    subtables: &[Subtable],
    composites: &[Composite<'_>],
) -> Vec<u8> {
    let n = glyphs.len() as u16;
    let mut outlines: Vec<Vec<u8>> = glyphs.iter().map(|g| box_outline(g.ink)).collect();
    for &(glyph, parts) in composites {
        outlines[glyph] = composite_outline(parts);
    }
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for o in &outlines {
        loca.extend(be32(glyf.len() as u32));
        glyf.extend_from_slice(o);
    }
    loca.extend(be32(glyf.len() as u32));

    let mut head = Vec::new();
    head.extend(be32(0x0001_0000));
    head.extend(be32(0));
    head.extend(be32(0));
    head.extend(be32(0x5F0F_3CF5)); // magicNumber
    head.extend(be16(0));
    head.extend(be16(1000)); // unitsPerEm
    head.extend([0u8; 16]);
    head.extend(be16(0));
    head.extend(be16(0));
    head.extend(be16(1000));
    head.extend(be16(700));
    head.extend(be16(0));
    head.extend(be16(8));
    head.extend(be16(2));
    head.extend(be16(1)); // indexToLocFormat: long
    head.extend(be16(0));

    let mut hhea = Vec::new();
    hhea.extend(be32(0x0001_0000));
    hhea.extend(be16(800));
    hhea.extend((-200i16).to_be_bytes());
    hhea.extend(be16(0));
    hhea.extend(be16(1000));
    hhea.extend([0u8; 22]);
    hhea.extend(be16(n)); // numberOfHMetrics

    let mut hmtx = Vec::new();
    for _ in glyphs {
        hmtx.extend(be16(1000));
        hmtx.extend(be16(0));
    }

    let mut maxp = Vec::new();
    maxp.extend(be32(0x0001_0000));
    maxp.extend(be16(n));
    maxp.extend([0u8; 26]);

    // post 2.0: every name but .notdef is a custom name (index 258 + k).
    let mut post = Vec::new();
    post.extend(be32(0x0002_0000));
    post.extend([0u8; 28]);
    post.extend(be16(n));
    let mut names = Vec::new();
    let mut custom = 0u16;
    for g in glyphs {
        if g.name == ".notdef" {
            post.extend(be16(0));
        } else {
            post.extend(be16(258 + custom));
            custom += 1;
            names.push(g.name.len() as u8);
            names.extend_from_slice(g.name.as_bytes());
        }
    }
    post.extend(names);

    let mut cmap = Vec::new();
    cmap.extend(be16(0));
    cmap.extend(be16(subtables.len() as u16));
    let bodies: Vec<Vec<u8>> = subtables
        .iter()
        .map(|s| {
            if (s.platform, s.encoding) == (1, 0) && s.map.iter().any(|m| m.1 == 0) {
                format6(&s.map)
            } else if (s.platform, s.encoding) == (1, 0) {
                format0(&s.map)
            } else {
                format4(&s.map)
            }
        })
        .collect();
    let mut offset = 4 + 8 * subtables.len();
    for (s, body) in subtables.iter().zip(&bodies) {
        cmap.extend(be16(s.platform));
        cmap.extend(be16(s.encoding));
        cmap.extend(be32(offset as u32));
        offset += body.len();
    }
    for body in &bodies {
        cmap.extend_from_slice(body);
    }

    let tables: [(&[u8; 4], &Vec<u8>); 8] = [
        (b"cmap", &cmap),
        (b"glyf", &glyf),
        (b"head", &head),
        (b"hhea", &hhea),
        (b"hmtx", &hmtx),
        (b"loca", &loca),
        (b"maxp", &maxp),
        (b"post", &post),
    ];
    let num_tables = tables.len() as u16;
    let mut out = Vec::new();
    out.extend(be32(0x0001_0000));
    out.extend(be16(num_tables));
    let entry_selector = 15 - num_tables.leading_zeros() as u16;
    let search_range = (1u16 << entry_selector) * 16;
    out.extend(be16(search_range));
    out.extend(be16(entry_selector));
    out.extend(be16(num_tables * 16 - search_range));
    let mut offset = 12 + 16 * tables.len();
    for (tag, data) in &tables {
        out.extend_from_slice(*tag);
        out.extend(be32(0));
        out.extend(be32(offset as u32));
        out.extend(be32(data.len() as u32));
        offset += data.len().div_ceil(4) * 4;
    }
    for (_, data) in &tables {
        out.extend_from_slice(data);
        out.extend(std::iter::repeat_n(0u8, data.len().div_ceil(4) * 4 - data.len()));
    }
    out
}

/// A one-page PDF showing `shown` (raw codes) at 100 pt in a simple
/// TrueType font embedded as `/FontFile2`, with descriptor `/Flags flags`
/// and the font-dictionary entries `encoding` (e.g. `/Encoding
/// /WinAnsiEncoding`, or empty).
pub fn page(font_program: &[u8], flags: u32, encoding: &str, shown: &[u8]) -> Vec<u8> {
    let mut content = b"BT /F1 100 Tf 20 40 Td <".to_vec();
    content.extend(shown.iter().flat_map(|b| format!("{b:02X}").into_bytes()));
    content.extend_from_slice(b"> Tj ET");
    let widths: String = (0..256).map(|_| "1000 ").collect();
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 160] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
    ];
    let mut stream = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(&content);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);
    objects.push(
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /BoxFont {encoding} \
             /FirstChar 0 /LastChar 255 /Widths [{widths}] /FontDescriptor 6 0 R >>"
        )
        .into_bytes(),
    );
    objects.push(
        format!(
            "<< /Type /FontDescriptor /FontName /BoxFont /Flags {flags} \
             /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
             /CapHeight 700 /StemV 80 /FontFile2 7 0 R >>"
        )
        .into_bytes(),
    );
    let mut file = format!("<< /Length {} >>\nstream\n", font_program.len()).into_bytes();
    file.extend_from_slice(font_program);
    file.extend_from_slice(b"\nendstream");
    objects.push(file);

    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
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
