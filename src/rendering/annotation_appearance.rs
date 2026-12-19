//! Appearance streams for markup annotations that carry none.
//!
//! ISO 32000-1:2008 §12.5.5 makes an annotation's `/AP` optional, and the
//! annotation types' own tables say what the annotation is without one:
//! Table 164 gives every annotation its colour `/C`, opacity `/CA` and
//! `/Border` width; Table 166 a `/BS` width and dash; Table 177 a Square or
//! Circle its interior colour `/IC`; Table 179 a text-markup annotation its
//! `/QuadPoints`; Table 182 an Ink annotation its `/InkList`. A page whose
//! only mark was a `/Square` with `/C [1 0 0] /IC [1 1 0]` and no `/AP`
//! painted nothing where pdfium and poppler paint a yellow box with a red
//! border.
//!
//! The appearance is written as a content stream and drawn by the same form
//! machinery an authored `/AP` goes through, so opacity (an `ExtGState`),
//! dashes and stroke geometry are the renderer's own and not a second
//! implementation of them. The strokes and offsets follow pdfium's
//! `CPDF_GenerateAP`, the generator whose rasters this crate is measured
//! against: a Square or Circle border is drawn inside `/Rect`; an Underline
//! is a 1-unit bar just above the quad's bottom; a StrikeOut a 1-unit line
//! through its middle; a Squiggly a zigzag 2 units tall along its bottom.
//!
//! Highlight is drawn elsewhere (`render_quadpoint_highlight`), with the
//! Multiply blend that keeps the marked text readable. Line, PolyLine and
//! Polygon are drawn from /L and /Vertices with Table 176 endings and Table
//! 175 leaders; FreeText from /Contents in its /DA size and colour, set in
//! Helvetica; Text, Stamp, FileAttachment and Caret as their standard icons
//!. Popup has no appearance of its own (Table 183).

use crate::object::Object;
use std::collections::HashMap;
use std::fmt::Write as _;

/// A synthesised appearance: a content stream in page space, and the form
/// dictionary (`/BBox`, `/Resources`) it is drawn through.
pub(crate) struct SynthesisedAppearance {
    pub content: Vec<u8>,
    pub form_dict: HashMap<String, Object>,
}

/// The appearance the annotation's own entries describe, when this module
/// knows how to draw its subtype and the entries give it something to paint.
///
/// `resolve` turns an indirect object into its value; the entries this reads
/// are usually direct, but a producer may write `/InkList` or `/QuadPoints`
/// as a reference.
#[cfg(test)]
pub(crate) fn synthesise(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> Option<SynthesisedAppearance> {
    synthesise_with_fonts(dict, resolve, &|_| None)
}

/// [`synthesise`], with `font_of` giving the font dictionary the form's default
/// resources (`/AcroForm /DR /Font`) hold under a name: a `/DA` string names the
/// font its text is set in by that name (Table 174, §12.7.3.3).
#[cfg(test)]
pub(crate) fn synthesise_with_fonts(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
    font_of: &dyn Fn(&str) -> Option<(Object, Option<crate::fonts::FontInfo>)>,
) -> Option<SynthesisedAppearance> {
    synthesise_in_form(dict, resolve, font_of, &|_| None)
}

/// [`synthesise_with_fonts`], with `form_entry` giving an entry of the
/// interactive form dictionary: Table 218's `/DA` and `/Q` are the defaults of
/// a field that has neither.
pub(crate) fn synthesise_in_form(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
    font_of: &dyn Fn(&str) -> Option<(Object, Option<crate::fonts::FontInfo>)>,
    form_entry: FormEntry<'_>,
) -> Option<SynthesisedAppearance> {
    let subtype = dict.get("Subtype").and_then(Object::as_name)?;
    let rect = normalised_rect(&numbers(dict.get("Rect"), resolve)?)?;
    // Table 164 gives /C no default; pdfium strokes black without one, and
    // so does this. Table 177's /IC has none either, and without one there
    // is no interior to paint.
    let stroke = Colour::from_entry(dict.get("C"), resolve).unwrap_or(Colour::Rgb(0.0, 0.0, 0.0));
    let opacity = dict
        .get("CA")
        .and_then(number)
        .unwrap_or(1.0)
        .clamp(0.0, 1.0);

    let mut content = String::from("/GS gs\n");
    // Resources an arm needs beyond the graphics state: a font for a stamp's
    // label, an icon XObject for a pushbutton.
    let mut extra_resources: Vec<(&str, String, Object)> = Vec::new();
    let body = match subtype {
        "Line" | "PolyLine" | "Polygon" => {
            // Table 175 /L, Table 178 /Vertices, stroked in /C at the border
            // width; a polygon closes and fills in /IC; /LE ends a line or
            // polyline, its closed shapes filled in /IC.
            let width = border_width(dict, resolve);
            let fill = Colour::from_entry(dict.get("IC"), resolve).unwrap_or(Colour::Transparent);
            let mut points: Vec<[f32; 2]> = match subtype {
                "Line" => numbers(dict.get("L"), resolve)?.as_chunks::<2>().0.to_vec(),
                _ => numbers(dict.get("Vertices"), resolve)?
                    .as_chunks::<2>()
                    .0
                    .to_vec(),
            };
            if points.len() < 2 || points.iter().flatten().any(|v| !v.is_finite()) {
                return None;
            }
            // Table 175: with leader lines, /L gives the leaders' endpoints and
            // the line proper runs LL away from them; its endings go on it.
            let leaders = if subtype == "Line" {
                Leaders::of(dict, resolve, points[0], points[1])
            } else {
                None
            };
            if let Some(leaders) = &leaders {
                points = vec![leaders.line_start, leaders.line_end];
            }
            let strokes = width > 0.0 && stroke.paints();
            let mut s = String::new();
            s.push_str(&fill.operator(Paint::Fill));
            s.push_str(&stroke.operator(Paint::Stroke));
            let _ = writeln!(s, "{} w 1 j", num(width.max(0.0)));
            s.push_str(&dash_operator(dict, resolve));
            let mut path = format!("{} {} m", num(points[0][0]), num(points[0][1]));
            for p in &points[1..] {
                let _ = write!(path, " {} {} l", num(p[0]), num(p[1]));
            }
            if subtype == "Polygon" {
                let op = paint_operator(strokes, fill.paints())?;
                let _ = writeln!(s, "{path} h {op}");
            } else {
                if !strokes {
                    return None;
                }
                let _ = writeln!(s, "{path} S");
                if let Some(leaders) = &leaders {
                    s.push_str(&leaders.strokes());
                }
                let endings: Vec<String> = dict
                    .get("LE")
                    .and_then(|o| resolve_value(o, resolve))
                    .and_then(|o| o.as_array().cloned())
                    .unwrap_or_default()
                    .iter()
                    .map(|o| o.as_name().unwrap_or("None").to_string())
                    .collect();
                let n = points.len();
                let head = endings.first().map_or("None", String::as_str);
                let tail = endings.get(1).map_or("None", String::as_str);
                s.push_str(&line_ending(head, points[0], points[1], width, fill.paints()));
                s.push_str(&line_ending(tail, points[n - 1], points[n - 2], width, fill.paints()));
            }
            s
        },
        "FreeText" => {
            // Table 174: /Contents set in /DA's font, size and colour inside
            // /Rect, wrapped to its width and aligned by /Q.
            let text = match dict
                .get("Contents")
                .and_then(|o| resolve_value(o, resolve))?
            {
                Object::String(bytes) => crate::optional_content::decode_pdf_text_string(&bytes),
                _ => return None,
            };
            if text.trim().is_empty() {
                return None;
            }
            // A tab is drawn as the space it stands for here, and measured as one.
            let text = text.replace('\t', " ");
            let da = match dict.get("DA").and_then(|o| resolve_value(o, resolve)) {
                Some(Object::String(b)) => String::from_utf8_lossy(&b).into_owned(),
                _ => String::new(),
            };
            let (size, colour_ops) = crate::annotations::parse_da(&da);
            let size = if size > 0.0 { size } else { 12.0 };
            // Table 174, §12.7.3.3: the note is set in the /DA font. A font of
            // the default resources that is not a standard one (TrueType,
            // embedded, composite with an Identity CMap) is used as declared,
            // in its own codes and widths, when it has a code for every
            // character of the note; when it has not, the text is refused (not
            // drawn, and reported) rather than set in a different face.
            let declared = declared_da_font(&da, font_of);
            let declared_codes = declared.as_ref().map(|(name, _, info)| {
                crate::editor::da_font_codes(Some(info), &text).map_err(|why| {
                    super::page_renderer::report_skipped(format!(
                        "a note without an appearance is set in its /DA font /{name}, but {why}; \
                         its text is not drawn"
                    ));
                })
            });
            // Text the stand-in font cannot show leaves the note's border to
            // draw and no text.
            let showable = match &declared_codes {
                Some(codes) => codes.is_ok(),
                None => encodable_or_warn(&text, "FreeText"),
            };
            // The /DA font when it is a standard font; otherwise Helvetica, said so.
            let base_font = if declared.is_some() {
                String::new()
            } else {
                da_base_font(&da, font_of, "a note")
            };
            let q = dict.get("Q").and_then(number).unwrap_or(0.0) as i32;
            let margin = 2.0 + border_width(dict, resolve).max(0.0);
            let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
            // Only the lines /Rect can show are laid out.
            let max_lines = ((h / (size * 1.15)).ceil().max(0.0) as usize).saturating_add(1);
            let max_width = (w - 2.0 * margin).max(size);
            let lines = match (&declared, &declared_codes) {
                (Some((_, _, info)), Some(Ok(codes))) => wrap_by(
                    &|c| codes.code(c).map_or(0.0, |code| info.get_glyph_width(code)),
                    &text,
                    size,
                    max_width,
                    max_lines,
                ),
                (Some(_), _) => Vec::new(),
                _ => wrap_in(&base_font, &text, size, max_width, max_lines),
            };
            let mut s = String::new();
            let width = border_width(dict, resolve);
            if width > 0.0 && dict.contains_key("BS") {
                let _ = writeln!(
                    s,
                    "q {colour_ops} {} w {} {} {} {} re S Q",
                    num(width),
                    num(rect[0] + width / 2.0),
                    num(rect[1] + width / 2.0),
                    num(w - width),
                    num(h - width)
                );
            }
            if !showable && s.is_empty() {
                return None;
            }
            if showable {
                let _ = writeln!(s, "BT /F0 {} Tf {colour_ops}", num(size));
                let mut y = rect[3] - margin - size * 0.8;
                for (line, line_width) in lines {
                    if y < rect[1] - size {
                        break;
                    }
                    let x = match q {
                        1 => rect[0] + (w - line_width) / 2.0,
                        2 => rect[2] - margin - line_width,
                        _ => rect[0] + margin,
                    };
                    let operand = match &declared_codes {
                        Some(Ok(codes)) => codes.operand(&line).unwrap_or_default(),
                        _ => format!("({})", escape(&line)),
                    };
                    let _ = writeln!(s, "1 0 0 1 {} {} Tm {operand} Tj", num(x), num(y));
                    y -= size * 1.15;
                }
                s.push_str("ET\n");
                let font = match declared {
                    Some((_, dict, _)) => dict,
                    None => {
                        let mut font = HashMap::new();
                        font.insert("Type".to_string(), Object::Name("Font".to_string()));
                        font.insert("Subtype".to_string(), Object::Name("Type1".to_string()));
                        font.insert("BaseFont".to_string(), Object::Name(base_font));
                        font.insert(
                            "Encoding".to_string(),
                            Object::Name("WinAnsiEncoding".to_string()),
                        );
                        Object::Dictionary(font)
                    },
                };
                extra_resources.push(("Font", "F0".to_string(), font));
            }
            s
        },
        "Sound" => {
            // Table 185: readers provide at least Speaker (the default) and
            // Mic.
            let icon = match dict.get("Name").and_then(Object::as_name) {
                Some("Mic") => {
                    "0.06 w 0.38 0.45 0.24 0.45 re b 0.25 0.55 m 0.25 0.3 0.75 0.3 0.75 0.55 c S \
                     0.5 0.3 m 0.5 0.12 l S 0.3 0.12 m 0.7 0.12 l S\n"
                },
                _ => {
                    "0.06 w 0.1 0.38 m 0.3 0.38 l 0.55 0.15 l 0.55 0.85 l 0.3 0.62 l 0.1 0.62 l h b \
                     0.68 0.35 m 0.76 0.45 0.76 0.55 0.68 0.65 c S \
                     0.78 0.25 m 0.92 0.42 0.92 0.58 0.78 0.75 c S\n"
                },
            };
            let mut s = stroke.operator(Paint::Fill);
            s.push_str(&stroke.operator(Paint::Stroke));
            let _ = writeln!(
                s,
                "q {} 0 0 {} {} {} cm",
                num(rect[2] - rect[0]),
                num(rect[3] - rect[1]),
                num(rect[0]),
                num(rect[1])
            );
            s.push_str(icon);
            s.push_str("Q\n");
            s
        },
        "Movie" => {
            // Table 295: a /Poster stream is the image shown for the movie.
            // /Poster true asks for the movie's own first frame, which this
            // crate cannot decode, so nothing is drawn for it.
            let movie = dict.get("Movie").and_then(|o| resolve_value(o, resolve))?;
            let poster_ref = movie.as_dict()?.get("Poster")?.clone();
            let poster = resolve_value(&poster_ref, resolve)?;
            if poster.as_dict()?.get("Subtype").and_then(Object::as_name) != Some("Image") {
                return None;
            }
            extra_resources.push(("XObject", "P0".to_string(), poster_ref));
            format!(
                "q {} 0 0 {} {} {} cm /P0 Do Q\n",
                num(rect[2] - rect[0]),
                num(rect[3] - rect[1]),
                num(rect[0]),
                num(rect[1])
            )
        },
        "Link" => {
            // Table 164: the border is drawn in /C, at /BS /W or /Border's
            // width (default 1); no colour or no width is no border.
            let width = border_width(dict, resolve);
            let colour = Colour::from_entry(dict.get("C"), resolve)?;
            // A border as wide as the rectangle's smaller side or wider
            // outlines no rectangle: stroked inside it, its inner edges cross
            // and the stroke spills over the page around the link.
            let smaller_side = (rect[2] - rect[0]).abs().min((rect[3] - rect[1]).abs());
            if width <= 0.0 || width >= smaller_side || !colour.paints() {
                return None;
            }
            let inset = width / 2.0;
            let mut s = colour.operator(Paint::Stroke);
            let _ = writeln!(s, "{} w", num(width));
            s.push_str(&dash_operator(dict, resolve));
            let _ = writeln!(
                s,
                "{} {} {} {} re S",
                num(rect[0] + inset),
                num(rect[1] + inset),
                num(rect[2] - rect[0] - width),
                num(rect[3] - rect[1] - width)
            );
            s
        },
        "Text" | "FileAttachment" | "Caret" => {
            let name = dict.get("Name").and_then(Object::as_name);
            let icon = match subtype {
                // Table 172: Note by default.
                "Text" => text_icon(name.unwrap_or("Note")),
                // Table 184: PushPin by default.
                "FileAttachment" => attachment_icon(name.unwrap_or("PushPin")),
                // Table 180: /Sy /P adds a paragraph symbol to the caret.
                _ => caret_icon(dict.get("Sy").and_then(Object::as_name) == Some("P")),
            };
            // A note is filled in its colour (yellow when it names none) and
            // outlined in black; the other icons are drawn in their colour.
            let fill = match subtype {
                "Text" => Colour::from_entry(dict.get("C"), resolve)
                    .filter(Colour::paints)
                    .unwrap_or(Colour::Rgb(1.0, 0.82, 0.0)),
                _ => stroke.clone(),
            };
            let mut s = String::new();
            s.push_str(&fill.operator(Paint::Fill));
            s.push_str(
                &(if subtype == "Text" {
                    Colour::Rgb(0.0, 0.0, 0.0)
                } else {
                    stroke.clone()
                })
                .operator(Paint::Stroke),
            );
            // §12.5.6.4: a text annotation behaves as if NoZoom and NoRotate
            // were set — its icon keeps its own size, at the upper-left corner
            // of /Rect, however large /Rect is. The other icons fill /Rect.
            let (w, h, x, y) = if subtype == "Text" {
                let side = NOTE_ICON_SIDE
                    .min((rect[2] - rect[0]).abs())
                    .min((rect[3] - rect[1]).abs());
                (side, side, rect[0], rect[3] - side)
            } else {
                (rect[2] - rect[0], rect[3] - rect[1], rect[0], rect[1])
            };
            let _ = writeln!(s, "q {} 0 0 {} {} {} cm", num(w), num(h), num(x), num(y));
            s.push_str(icon);
            s.push_str("Q\n");
            s
        },
        "Stamp" => {
            // Table 181: Draft by default. The label is the name, spaced as
            // the standard stamps print it; another name is an icon of the
            // application that made the stamp, with no appearance to draw.
            let name = dict
                .get("Name")
                .and_then(Object::as_name)
                .unwrap_or("Draft");
            let label = stamp_label(name)?;
            let colour = Colour::from_entry(dict.get("C"), resolve)
                .filter(Colour::paints)
                .unwrap_or(Colour::Rgb(0.75, 0.1, 0.1));
            let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
            let border = (h.min(w) * 0.06).clamp(1.0, 4.0);
            // Helvetica-Bold capitals average about 0.72 em.
            let chars = label.chars().count().max(1) as f32;
            let size = (h * 0.5).min((w - 4.0 * border) / (0.72 * chars)).max(1.0);
            let text_w = 0.72 * chars * size;
            let mut s = colour.operator(Paint::Stroke);
            s.push_str(&colour.operator(Paint::Fill));
            let _ = writeln!(
                s,
                "{} w {} {} {} {} re S",
                num(border),
                num(rect[0] + border / 2.0),
                num(rect[1] + border / 2.0),
                num(w - border),
                num(h - border)
            );
            let _ = writeln!(
                s,
                "BT /F0 {} Tf {} {} Td ({}) Tj ET",
                num(size),
                num(rect[0] + (w - text_w) / 2.0),
                num(rect[1] + (h - size * 0.72) / 2.0),
                label
            );
            let mut font = HashMap::new();
            font.insert("Type".to_string(), Object::Name("Font".to_string()));
            font.insert("Subtype".to_string(), Object::Name("Type1".to_string()));
            font.insert("BaseFont".to_string(), Object::Name("Helvetica-Bold".to_string()));
            font.insert("Encoding".to_string(), Object::Name("WinAnsiEncoding".to_string()));
            extra_resources.push(("Font", "F0".to_string(), Object::Dictionary(font)));
            s
        },
        "Widget" if is_variable_text_widget(dict, resolve) => widget_variable_text_body(
            dict,
            resolve,
            rect,
            font_of,
            form_entry,
            &mut extra_resources,
        )?,
        "Widget" => {
            // Table 189: a pushbutton shows its /MK /I icon unless /TP is 0
            // (caption only, the default), fitted to the widget proportionally
            // and centred (the /IF default).
            let mk = dict.get("MK").and_then(|o| resolve_value(o, resolve))?;
            let mk = mk.as_dict()?;
            let tp = mk.get("TP").and_then(number).unwrap_or(0.0);
            let icon_ref = mk.get("I")?.clone();
            if tp == 0.0 {
                return None;
            }
            let icon = resolve_value(&icon_ref, resolve)?;
            let bbox = numbers(icon.as_dict()?.get("BBox"), resolve)
                .and_then(|b| normalised_rect(&b))
                .unwrap_or([0.0, 0.0, 1.0, 1.0]);
            let (iw, ih) = (bbox[2] - bbox[0], bbox[3] - bbox[1]);
            let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
            if iw <= 0.0 || ih <= 0.0 {
                return None;
            }
            let scale = (w / iw).min(h / ih);
            let (dx, dy) = (
                rect[0] + (w - iw * scale) / 2.0 - bbox[0] * scale,
                rect[1] + (h - ih * scale) / 2.0 - bbox[1] * scale,
            );
            extra_resources.push(("XObject", "I0".to_string(), icon_ref));
            format!("q {} 0 0 {} {} {} cm /I0 Do Q\n", num(scale), num(scale), num(dx), num(dy))
        },
        "Square" | "Circle" => {
            let fill = Colour::from_entry(dict.get("IC"), resolve).unwrap_or(Colour::Transparent);
            let width = border_width(dict, resolve);
            let paint = paint_operator(width > 0.0 && stroke.paints(), fill.paints())?;
            let mut s = String::new();
            s.push_str(&fill.operator(Paint::Fill));
            s.push_str(&stroke.operator(Paint::Stroke));
            let _ = writeln!(s, "{} w", num(width));
            s.push_str(&dash_operator(dict, resolve));
            // Table 177 /RD: the shape is inset from /Rect by its left, top,
            // right and bottom differences. Then, as pdfium draws it, the
            // border lies inside: the stroke is centred on a rectangle
            // deflated by half its width.
            let rd = numbers(dict.get("RD"), resolve)
                .filter(|v| v.len() == 4 && v.iter().all(|x| x.is_finite() && *x >= 0.0))
                .unwrap_or_else(|| vec![0.0; 4]);
            let inset = if width > 0.0 { width / 2.0 } else { 0.0 };
            let [x0, y0, x1, y1] = [
                rect[0] + rd[0] + inset,
                rect[1] + rd[3] + inset,
                rect[2] - rd[2] - inset,
                rect[3] - rd[1] - inset,
            ];
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
            let style = border_style(dict, resolve);
            if style == "U" {
                // Table 166 /U: the border is one line along the bottom.
                if fill.paints() {
                    let _ = writeln!(
                        s,
                        "{} {} {} {} re f",
                        num(x0),
                        num(y0),
                        num(x1 - x0),
                        num(y1 - y0)
                    );
                }
                if width > 0.0 && stroke.paints() {
                    let _ = writeln!(s, "{} {} m {} {} l S", num(x0), num(y0), num(x1), num(y0));
                }
            } else if subtype == "Square" {
                // Table 164: without /BS, /Border's first two numbers are the
                // corners' horizontal and vertical radii.
                match border_radii(dict, resolve) {
                    Some((rx, ry)) => {
                        s.push_str(&rounded_rect_path(x0, y0, x1, y1, rx, ry));
                        let _ = writeln!(s, " {paint}");
                    },
                    None => {
                        let _ = writeln!(
                            s,
                            "{} {} {} {} re {paint}",
                            num(x0),
                            num(y0),
                            num(x1 - x0),
                            num(y1 - y0)
                        );
                    },
                }
            } else {
                s.push_str(&ellipse_path(x0, y0, x1, y1));
                let _ = writeln!(s, " {paint}");
            }
            s
        },
        "Ink" => {
            let width = border_width(dict, resolve);
            if width <= 0.0 || !stroke.paints() {
                return None;
            }
            let ink_list = resolve_value(dict.get("InkList")?, resolve)?;
            let mut s = String::new();
            s.push_str(&stroke.operator(Paint::Stroke));
            let _ = writeln!(s, "{} w 1 J 1 j", num(width));
            s.push_str(&dash_operator(dict, resolve));
            let mut any = false;
            for path in ink_list.as_array()? {
                let pts = numbers(Some(path), resolve).unwrap_or_default();
                let mut it = pts.as_chunks::<2>().0.iter();
                let Some(first) = it.next() else { continue };
                let _ = write!(s, "{} {} m", num(first[0]), num(first[1]));
                let mut points = 1;
                for p in it {
                    let _ = write!(s, " {} {} l", num(p[0]), num(p[1]));
                    points += 1;
                }
                if points == 1 {
                    // A single point is a dot: a zero-length segment with
                    // round caps.
                    let _ = write!(s, " {} {} l", num(first[0]), num(first[1]));
                }
                s.push_str(" S\n");
                any = true;
            }
            if !any {
                return None;
            }
            s
        },
        "Underline" | "StrikeOut" | "Squiggly" => {
            if !stroke.paints() {
                return None;
            }
            let quads = numbers(dict.get("QuadPoints"), resolve)?;
            let mut s = String::new();
            s.push_str(&stroke.operator(Paint::Fill));
            s.push_str(&stroke.operator(Paint::Stroke));
            s.push_str("1 w\n");
            for q in quads.as_chunks::<8>().0 {
                // Table 179: the text runs along the edge from the first
                // point to the second. A quad whose corners sit on its box
                // is marked in that box. Any other is marked in its own
                // frame: along that edge, with the quad's extent across it.
                let (bx0, bx1) =
                    (q[0].min(q[2]).min(q[4]).min(q[6]), q[0].max(q[2]).max(q[4]).max(q[6]));
                let (by0, by1) =
                    (q[1].min(q[3]).min(q[5]).min(q[7]), q[1].max(q[3]).max(q[5]).max(q[7]));
                let tol = 1e-3 * (bx1 - bx0).max(by1 - by0).max(1.0);
                let on_box = q.as_chunks::<2>().0.iter().all(|p| {
                    ((p[0] - bx0).abs() <= tol || (p[0] - bx1).abs() <= tol)
                        && ((p[1] - by0).abs() <= tol || (p[1] - by1).abs() <= tol)
                });
                let along = (q[2] - q[0], q[3] - q[1]);
                let along_len = along.0.hypot(along.1);
                let rotated = !on_box && along_len > 0.0 && along_len.is_finite();
                let (x0, x1, y0, y1) = if rotated {
                    let (ux, uy) = (along.0 / along_len, along.1 / along_len);
                    let (mut u0, mut u1, mut v0, mut v1) =
                        (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
                    for p in q.as_chunks::<2>().0 {
                        let (pu, pv) = (p[0] * ux + p[1] * uy, -p[0] * uy + p[1] * ux);
                        u0 = u0.min(pu);
                        u1 = u1.max(pu);
                        v0 = v0.min(pv);
                        v1 = v1.max(pv);
                    }
                    if !(u1 > u0 && v1 > v0) {
                        continue;
                    }
                    // Local (0, 0) is the corner of the quad's frame.
                    let _ = writeln!(
                        s,
                        "q {} {} {} {} {} {} cm",
                        num(ux),
                        num(uy),
                        num(-uy),
                        num(ux),
                        num(u0 * ux - v0 * uy),
                        num(u0 * uy + v0 * ux)
                    );
                    (0.0, u1 - u0, 0.0, v1 - v0)
                } else {
                    (bx0, bx1, by0, by1)
                };
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                match subtype {
                    "Underline" => {
                        let _ =
                            writeln!(s, "{} {} {} 1 re f", num(x0), num(y0 + 1.0), num(x1 - x0));
                    },
                    "StrikeOut" => {
                        let mid = (y0 + y1) / 2.0;
                        let _ =
                            writeln!(s, "{} {} m {} {} l S", num(x0), num(mid), num(x1), num(mid));
                    },
                    _ => {
                        // A zigzag of half-period 2 between the quad's bottom
                        // and 2 units above it. The number of turns is
                        // counted, not stepped to: at the magnitudes a quad
                        // may name, adding 2 to x no longer changes it, and a
                        // quad wider than a page would ask for a turn every
                        // 2 units of it. Past `MAX_TURNS` the turns stretch.
                        const MAX_TURNS: u32 = 4096;
                        let amplitude = 2.0;
                        let (lo, hi) = (y0, y0 + amplitude);
                        let width = f64::from(x1) - f64::from(x0);
                        let turns = (width / 2.0).floor().clamp(0.0, f64::from(MAX_TURNS)) as u32;
                        let step = if turns == 0 {
                            width
                        } else {
                            width / f64::from(turns)
                        }
                        .min(2.0)
                        .max(width / f64::from(MAX_TURNS));
                        let _ = write!(s, "{} {} m", num(x0), num(hi));
                        let mut up = false;
                        let mut last_x = f64::from(x0);
                        for i in 1..=turns {
                            let x = f64::from(x0) + f64::from(i) * step;
                            if x >= f64::from(x1) {
                                break;
                            }
                            let _ =
                                write!(s, " {} {} l", num(x as f32), num(if up { hi } else { lo }));
                            last_x = x;
                            up = !up;
                        }
                        // Finish on the right edge at the height the slope
                        // would have reached there.
                        let remainder = ((f64::from(x1) - last_x) as f32).min(amplitude);
                        let y_end = if up { lo + remainder } else { hi - remainder };
                        let _ = writeln!(s, " {} {} l S", num(x1), num(y_end));
                    },
                }
                if rotated {
                    s.push_str("Q\n");
                }
            }
            if s.trim_end().ends_with("1 w") {
                return None; // every quad was degenerate
            }
            s
        },
        _ => return None,
    };
    content.push_str(&body);

    // §12.5.5 fits the form's /BBox to /Rect; making them the same box keeps
    // the page-space coordinates above where they are. Ink strokes and wide
    // borders may reach past /Rect, as pdfium allows, so the box is padded
    // by the stroke width rather than used as a clip.
    // Line endings reach past the line by a few widths.
    let pad = match subtype {
        "Line" | "PolyLine" | "Polygon" => (border_width(dict, resolve) * 6.0).max(12.0),
        _ => border_width(dict, resolve).max(1.0),
    };
    let bbox = Object::Array(vec![
        Object::Real((rect[0] - pad) as f64),
        Object::Real((rect[1] - pad) as f64),
        Object::Real((rect[2] + pad) as f64),
        Object::Real((rect[3] + pad) as f64),
    ]);
    let mut gs = HashMap::new();
    gs.insert("Type".to_string(), Object::Name("ExtGState".to_string()));
    gs.insert("CA".to_string(), Object::Real(opacity as f64));
    gs.insert("ca".to_string(), Object::Real(opacity as f64));
    gs.insert("AIS".to_string(), Object::Boolean(false));
    gs.insert("BM".to_string(), Object::Name("Normal".to_string()));
    let mut ext_g_state = HashMap::new();
    ext_g_state.insert("GS".to_string(), Object::Dictionary(gs));
    let mut resources = HashMap::new();
    resources.insert("ExtGState".to_string(), Object::Dictionary(ext_g_state));
    for (category, key, value) in extra_resources {
        let entry = resources
            .entry(category.to_string())
            .or_insert_with(|| Object::Dictionary(HashMap::new()));
        if let Object::Dictionary(d) = entry {
            d.insert(key, value);
        }
    }
    let mut form_dict = HashMap::new();
    form_dict.insert("Type".to_string(), Object::Name("XObject".to_string()));
    form_dict.insert("Subtype".to_string(), Object::Name("Form".to_string()));
    form_dict.insert("BBox".to_string(), bbox);
    form_dict.insert("Resources".to_string(), Object::Dictionary(resources));

    Some(SynthesisedAppearance {
        content: content.into_bytes(),
        form_dict,
    })
}

/// The value of an inheritable field entry (ISO 32000-1:2008 Table 220): the
/// widget's own, else the nearest ancestor's through `/Parent`. The walk is
/// bounded, so a `/Parent` loop ends it.
fn inherited_entry(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
    key: &str,
) -> Option<Object> {
    const MAX_DEPTH: usize = 32;
    let mut current = dict.clone();
    for _ in 0..MAX_DEPTH {
        if let Some(v) = current.get(key) {
            return resolve_value(v, resolve);
        }
        let parent = current
            .get("Parent")
            .and_then(|p| resolve_value(p, resolve))?;
        current = parent.as_dict()?.clone();
    }
    None
}

/// The entries of the interactive form a widget's appearance falls back to
/// (Table 218): `/DA` and `/Q` for a field that leaves them out.
pub(crate) type FormEntry<'a> = &'a dyn Fn(&str) -> Option<Object>;

/// Whether `dict` is a widget of a variable-text field (§12.7.3.3: text and
/// choice fields), the type its own or inherited `/FT` gives.
pub(crate) fn is_variable_text_widget(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> bool {
    dict.get("Subtype").and_then(Object::as_name) == Some("Widget")
        && matches!(
            inherited_entry(dict, resolve, "FT")
                .as_ref()
                .and_then(Object::as_name),
            Some("Tx" | "Ch")
        )
}

/// Whether an annotation has a normal appearance (§12.5.5) to draw: its
/// /AP holds an /N that is a stream, or a set of states `/AS` may select
/// from. Without one a reader constructs a widget's appearance from its
/// value (§12.7.3.3), as it does for a widget with no /AP at all.
pub(crate) fn has_normal_appearance(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> bool {
    let Some(ap) = dict.get("AP").and_then(resolve) else {
        return false;
    };
    let Some(n) = ap.as_dict().and_then(|d| d.get("N")).and_then(resolve) else {
        return false;
    };
    match n {
        Object::Stream { .. } => true,
        Object::Dictionary(states) => !states.is_empty(),
        _ => false,
    }
}

/// Whether a variable-text widget has text to show: a value, or for a list
/// box options (see [`widget_variable_text_body`]).
pub(crate) fn has_text_to_show(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> bool {
    let flags = inherited_entry(dict, resolve, "Ff")
        .and_then(|o| o.as_integer())
        .unwrap_or(0);
    match field_text(dict, resolve, flags) {
        Some(FieldText::Single(s)) => !s.is_empty(),
        Some(FieldText::List(options)) => !options.is_empty(),
        None => false,
    }
}

/// What a variable-text widget shows: for a text field its `/V`; for a combo
/// box the display text `/Opt` pairs with its value (Table 231: an entry is a
/// text string, or `[export display]`); for a list box its options from `/TI`
/// on, with whether each is selected. Empty when there is nothing to show.
enum FieldText {
    Single(String),
    List(Vec<(String, bool)>),
}

fn field_text(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
    flags: i64,
) -> Option<FieldText> {
    let text_of = |o: &Object| match resolve_value(o, resolve)? {
        Object::String(bytes) => Some(crate::optional_content::decode_pdf_text_string(&bytes)),
        Object::Name(n) => Some(n),
        _ => None,
    };
    let values: Vec<String> = match inherited_entry(dict, resolve, "V") {
        Some(Object::Array(items)) => items.iter().filter_map(text_of).collect(),
        Some(v) => text_of(&v).into_iter().collect(),
        None => Vec::new(),
    };
    match inherited_entry(dict, resolve, "FT")
        .as_ref()
        .and_then(Object::as_name)
    {
        Some("Tx") => values.into_iter().next().map(FieldText::Single),
        Some("Ch") => {
            // (export, display) of each option.
            let options: Vec<(String, String)> = inherited_entry(dict, resolve, "Opt")
                .and_then(|o| o.as_array().cloned())
                .unwrap_or_default()
                .iter()
                .filter_map(|entry| match resolve_value(entry, resolve)? {
                    Object::Array(pair) if pair.len() == 2 => {
                        Some((text_of(&pair[0])?, text_of(&pair[1])?))
                    },
                    other => {
                        let t = text_of(&other)?;
                        Some((t.clone(), t))
                    },
                })
                .collect();
            if flags & (1 << 17) != 0 {
                // A combo box shows its one value; an edited value that is
                // no option is shown as it is.
                let value = values.into_iter().next()?;
                let shown = options
                    .iter()
                    .find(|(export, _)| *export == value)
                    .map_or(value, |(_, display)| display.clone());
                Some(FieldText::Single(shown))
            } else {
                let top = inherited_entry(dict, resolve, "TI")
                    .and_then(|o| o.as_integer())
                    .and_then(|i| usize::try_from(i).ok())
                    .unwrap_or(0);
                // Table 231: /I lists the selected options' indices, and
                // wins over /V where the two could differ (several options
                // with one export value).
                let indices: Option<Vec<i64>> = inherited_entry(dict, resolve, "I")
                    .and_then(|o| o.as_array().cloned())
                    .map(|items| items.iter().filter_map(Object::as_integer).collect());
                Some(FieldText::List(
                    options
                        .into_iter()
                        .enumerate()
                        .skip(top)
                        .map(|(i, (export, display))| {
                            let selected = match &indices {
                                Some(indices) => indices.contains(&(i as i64)),
                                None => values.contains(&export),
                            };
                            (display, selected)
                        })
                        .collect(),
                ))
            }
        },
        _ => None,
    }
}

/// The content of a widget of a variable-text field (§12.7.3.3: "the
/// conforming reader shall construct an appearance stream dynamically" when
/// the file carries none, or when `/NeedAppearances` asks for it): the
/// widget's `/MK` background and border (Table 189), then the field's text
/// set in its `/DA` font, size and colour and aligned by `/Q`, the form's
/// `/DA` and `/Q` standing in for a field that has none (Table 218). A text
/// field shows its value, one character per cell for a comb field (Table
/// 228), wrapped for a multiline one and masked for a password field
/// (§12.7.4.3); a combo box the display text of its value; a list box its
/// options, the selected ones highlighted. The `/DA` font is the default
/// resources' font of that name, used in its own codes and widths; a standard
/// font stands for one this module cannot use, and says so.
///
/// `None` when there is nothing to draw, or the text cannot be drawn in its
/// font (reported).
///
/// A widget turned by `/MK /R` (Table 189: degrees counterclockwise, a
/// multiple of 90) is laid out in its own upright box and turned onto the
/// page.
fn widget_variable_text_body(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
    rect: [f32; 4],
    font_of: &dyn Fn(&str) -> Option<(Object, Option<crate::fonts::FontInfo>)>,
    form_entry: FormEntry<'_>,
    extra_resources: &mut Vec<(&'static str, String, Object)>,
) -> Option<String> {
    let rotation = dict
        .get("MK")
        .and_then(|o| resolve_value(o, resolve))
        .and_then(|mk| mk.as_dict()?.get("R").and_then(number))
        .map_or(0, |r| (r.round() as i64).rem_euclid(360));
    let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
    // The upright box and the matrix that turns it onto `rect`.
    let (upright, matrix) = match rotation {
        90 => ([0.0, 0.0, h, w], [0.0, 1.0, -1.0, 0.0, rect[2], rect[1]]),
        180 => ([0.0, 0.0, w, h], [-1.0, 0.0, 0.0, -1.0, rect[2], rect[3]]),
        270 => ([0.0, 0.0, h, w], [0.0, -1.0, 1.0, 0.0, rect[0], rect[3]]),
        0 => {
            return upright_variable_text(dict, resolve, rect, font_of, form_entry, extra_resources)
        },
        other => {
            super::page_renderer::report_skipped(format!(
                "a form field's /MK /R is {other}, not a multiple of 90; its value is drawn \
                 upright"
            ));
            return upright_variable_text(
                dict,
                resolve,
                rect,
                font_of,
                form_entry,
                extra_resources,
            );
        },
    };
    let body = upright_variable_text(dict, resolve, upright, font_of, form_entry, extra_resources)?;
    let m: Vec<String> = matrix.iter().map(|v| num(*v)).collect();
    Some(format!("q {} cm\n{body}Q\n", m.join(" ")))
}

/// The box of a widget (Table 189): `/MK /BG` fills its rectangle, `/MK /BC`
/// strokes its border at the `/BS` width, dashed or as an underline as `/BS`
/// says. Empty when the widget has neither.
fn widget_box(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
    rect: [f32; 4],
) -> String {
    let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
    let mut s = String::new();
    // Table 189: /MK /BG fills the widget, /MK /BC strokes its border at the
    // /BS width.
    let mk = dict
        .get("MK")
        .and_then(|o| resolve_value(o, resolve))
        .and_then(|o| o.as_dict().cloned());
    if let Some(mk) = &mk {
        let background = Colour::from_entry(mk.get("BG"), resolve).unwrap_or(Colour::Transparent);
        if background.paints() {
            s.push_str(&background.operator(Paint::Fill));
            let _ = writeln!(s, "{} {} {} {} re f", num(rect[0]), num(rect[1]), num(w), num(h));
        }
        let border = Colour::from_entry(mk.get("BC"), resolve).unwrap_or(Colour::Transparent);
        let width = border_width(dict, resolve);
        if border.paints() && width > 0.0 {
            s.push_str(&border.operator(Paint::Stroke));
            let _ = writeln!(s, "{} w", num(width));
            s.push_str(&dash_operator(dict, resolve));
            let underline = dict
                .get("BS")
                .and_then(|o| resolve_value(o, resolve))
                .and_then(|bs| bs.as_dict()?.get("S")?.as_name().map(str::to_string))
                .as_deref()
                == Some("U");
            if underline {
                let y = rect[1] + width / 2.0;
                let _ =
                    writeln!(s, "{} {} m {} {} l S", num(rect[0]), num(y), num(rect[2]), num(y));
            } else {
                let _ = writeln!(
                    s,
                    "{} {} {} {} re S",
                    num(rect[0] + width / 2.0),
                    num(rect[1] + width / 2.0),
                    num((w - width).max(0.0)),
                    num((h - width).max(0.0))
                );
            }
        }
    }
    s
}

/// [`widget_variable_text_body`] for a widget that is not turned.
fn upright_variable_text(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
    rect: [f32; 4],
    font_of: &dyn Fn(&str) -> Option<(Object, Option<crate::fonts::FontInfo>)>,
    form_entry: FormEntry<'_>,
    extra_resources: &mut Vec<(&'static str, String, Object)>,
) -> Option<String> {
    let flags = inherited_entry(dict, resolve, "Ff")
        .and_then(|o| o.as_integer())
        .unwrap_or(0);
    let multiline = flags & (1 << 12) != 0;
    let password = flags & (1 << 13) != 0;
    let file_select = flags & (1 << 20) != 0;
    let is_text = inherited_entry(dict, resolve, "FT")
        .as_ref()
        .and_then(Object::as_name)
        == Some("Tx");
    let comb_cells = (is_text && flags & (1 << 24) != 0 && !multiline && !password && !file_select)
        .then(|| inherited_entry(dict, resolve, "MaxLen").and_then(|o| o.as_integer()))
        .flatten()
        .filter(|&n| n > 0)
        .map(|n| n as usize);
    // A line break is one break whether written \r\n, \r or \n.
    let normalise = |s: &str| s.replace("\r\n", "\n").replace('\t', " ");
    // A field with nothing to show still shows its box.
    let frame = || {
        let frame = widget_box(dict, resolve, rect);
        (!frame.is_empty()).then_some(frame)
    };
    let Some(text) = field_text(dict, resolve, flags) else {
        return frame();
    };
    let shown = match text {
        FieldText::Single(s) if s.is_empty() => return frame(),
        FieldText::Single(s) if is_text && password => {
            FieldText::Single("*".repeat(s.chars().count()))
        },
        FieldText::Single(s) => FieldText::Single(normalise(&s)),
        FieldText::List(options) if options.is_empty() => return frame(),
        FieldText::List(options) => FieldText::List(
            options
                .into_iter()
                .map(|(s, on)| (s.replace(['\r', '\n', '\t'], " "), on))
                .collect(),
        ),
    };
    let all_text: String = match &shown {
        FieldText::Single(s) => s.clone(),
        FieldText::List(options) => options.iter().map(|(s, _)| s.as_str()).collect(),
    };
    let string_entry = |o: Option<Object>| match o {
        Some(Object::String(b)) => Some(String::from_utf8_lossy(&b).into_owned()),
        _ => None,
    };
    let da = string_entry(inherited_entry(dict, resolve, "DA"))
        .or_else(|| string_entry(form_entry("DA")))
        .unwrap_or_default();
    let (da_size, colour_ops) = crate::annotations::parse_da(&da);
    let q = inherited_entry(dict, resolve, "Q")
        .or_else(|| form_entry("Q"))
        .and_then(|o| o.as_integer())
        .unwrap_or(0);

    // The /DA font: a font of the default resources used as declared, or a
    // standard font.
    type Advance<'f> = Box<dyn Fn(char) -> f32 + 'f>;
    type Operand<'f> = Box<dyn Fn(&str) -> Option<String> + 'f>;
    let declared = declared_da_font(&da, font_of);
    let (advance, operand, font): (Advance<'_>, Operand<'_>, Object) = match declared {
        Some((name, font, info)) => {
            let codes = match crate::editor::da_font_codes(Some(&info), &all_text) {
                Ok(codes) => std::rc::Rc::new(codes),
                Err(why) => {
                    super::page_renderer::report_skipped(format!(
                        "a form field is drawn in its /DA font /{name}, but {why}; its value is \
                         not drawn"
                    ));
                    return None;
                },
            };
            let widths = std::rc::Rc::clone(&codes);
            (
                Box::new(move |c| {
                    widths
                        .code(c)
                        .map_or(0.0, |code| info.get_glyph_width(code))
                }),
                Box::new(move |s| codes.operand(s)),
                font,
            )
        },
        None => {
            if !encodable_or_warn(&all_text, "form field") {
                return None;
            }
            let base = da_base_font(&da, font_of, "a form field");
            let mut font = HashMap::new();
            font.insert("Type".to_string(), Object::Name("Font".to_string()));
            font.insert("Subtype".to_string(), Object::Name("Type1".to_string()));
            font.insert("BaseFont".to_string(), Object::Name(base.clone()));
            font.insert("Encoding".to_string(), Object::Name("WinAnsiEncoding".to_string()));
            (
                Box::new(move |c| advance_in(&base, c)),
                Box::new(|s| Some(format!("({})", escape(s)))),
                Object::Dictionary(font),
            )
        },
    };
    let em = |c: char| advance(c) / 1000.0;

    const PADDING: f32 = 2.0;
    let (w, h) = (rect[2] - rect[0], rect[3] - rect[1]);
    // §12.7.3.3: a size of 0 is auto: as large as fits the box.
    let size = if da_size > 0.0 {
        da_size
    } else {
        let by_height = (h * 0.66).max(1.0);
        let fitted = match &shown {
            FieldText::List(_) => 12.0_f32.min(by_height),
            FieldText::Single(_) if multiline => 12.0_f32.min(by_height),
            FieldText::Single(text) => {
                let needed = match comb_cells {
                    Some(cells) => {
                        let widest = text.chars().map(em).fold(0.0f32, f32::max);
                        (widest > 0.0).then(|| (w / cells as f32 - PADDING) / widest)
                    },
                    None => {
                        let line: f32 = text.chars().map(em).sum();
                        (line > 0.0).then(|| (w - 2.0 * PADDING) / line)
                    },
                };
                needed.map_or(by_height, |s| by_height.min(s))
            },
        };
        fitted.max(1.0)
    };

    let mut s = widget_box(dict, resolve, rect);

    let _ = writeln!(
        s,
        "q {} {} {} {} re W n",
        num(rect[0] + PADDING / 2.0),
        num(rect[1] + PADDING / 2.0),
        num((w - PADDING).max(0.0)),
        num((h - PADDING).max(0.0)),
    );
    let width_of = |line: &str| line.chars().map(em).sum::<f32>() * size;
    let x_for = |line_width: f32| match q {
        1 => rect[0] + (w - line_width) / 2.0,
        2 => rect[2] - PADDING - line_width,
        _ => rect[0] + PADDING,
    };
    let leading = size * 1.15;
    let mut text_ops = String::new();
    let mut show = |x: f32, y: f32, run: &str| -> Option<()> {
        let _ = writeln!(text_ops, "1 0 0 1 {} {} Tm {} Tj", num(x), num(y), operand(run)?);
        Some(())
    };
    match &shown {
        FieldText::List(options) => {
            // The highlight a list box's selected options are drawn on.
            let mut y_top = rect[3] - PADDING / 2.0;
            for (option, selected) in options {
                if y_top - leading < rect[1] - leading {
                    break;
                }
                if *selected {
                    let _ = writeln!(
                        s,
                        "0.6 0.757 0.855 rg {} {} {} {} re f",
                        num(rect[0] + PADDING / 2.0),
                        num(y_top - leading),
                        num((w - PADDING).max(0.0)),
                        num(leading)
                    );
                }
                show(x_for(width_of(option)), y_top - size * 0.95, option)?;
                y_top -= leading;
            }
        },
        FieldText::Single(text) if multiline => {
            let max_lines = ((h / leading).ceil().max(0.0) as usize).saturating_add(1);
            let mut y = rect[3] - PADDING - size * 0.8;
            for (line, line_width) in
                wrap_by(&*advance, text, size, (w - 2.0 * PADDING).max(size), max_lines)
            {
                if y < rect[1] - size {
                    break;
                }
                show(x_for(line_width), y, &line)?;
                y -= leading;
            }
        },
        FieldText::Single(text) => match comb_cells {
            Some(cells) => {
                let cell = w / cells as f32;
                let y = rect[1] + (h - size * 0.72) / 2.0;
                for (i, c) in text.chars().take(cells).enumerate() {
                    let x = rect[0] + i as f32 * cell + (cell - em(c) * size) / 2.0;
                    show(x, y, &c.to_string())?;
                }
            },
            None => {
                let line = text.replace('\n', " ");
                let y = rect[1] + (h - size * 0.72) / 2.0;
                show(x_for(width_of(&line)), y, &line)?;
            },
        },
    }
    let _ = write!(s, "BT /F0 {} Tf {colour_ops}\n{text_ops}ET\nQ\n", num(size));
    extra_resources.push(("Font", "F0".to_string(), font));
    Some(s)
}

/// The WinAnsi code (§D.2) that shows `c` in the Helvetica font these
/// appearances use; `None` when that font has no glyph for it.
fn winansi_code(c: char) -> Option<u8> {
    crate::fonts::encoding::unicode_to_winansi(c as u32)
}

/// The advance of `c` in 1000-unit em in the standard font `base`.
fn advance_in(base: &str, c: char) -> f32 {
    winansi_code(c).map_or(0.0, |code| {
        crate::fonts::font_dict::standard14_width(base, code).unwrap_or(556.0)
    })
}

/// The standard font a `/DA` string's font name selects, for a note's text.
///
/// The name is looked up in the form's default resources, where the document
/// defines it; the conventional AcroForm names (`Helv`, `HeBo`, `TiRo`, `TiBo`,
/// `Cour`, `CoBo`) stand for their standard fonts without an entry there. A
/// `/DA` with no font, or whose font is Helvetica, gives Helvetica. A font that
/// is not one of the standard text fonts cannot be used here (its program is not
/// embedded in the appearance): the note is set in Helvetica and the
/// substitution is reported, so a different face is never a silent one.
fn da_base_font(
    da: &str,
    font_of: &dyn Fn(&str) -> Option<(Object, Option<crate::fonts::FontInfo>)>,
    what: &str,
) -> String {
    let tokens: Vec<&str> = da.split_whitespace().collect();
    let Some(name) = tokens
        .iter()
        .position(|t| *t == "Tf")
        .and_then(|i| i.checked_sub(2))
        .and_then(|i| tokens.get(i))
        .and_then(|t| t.strip_prefix('/'))
    else {
        return "Helvetica".to_string();
    };
    let from_resources = font_of(name).and_then(|(font, _)| {
        let d = font.as_dict()?;
        (d.get("Subtype").and_then(Object::as_name) == Some("Type1")).then_some(())?;
        d.get("BaseFont")
            .and_then(Object::as_name)
            .map(str::to_string)
    });
    let conventional = match name {
        "Helv" => Some("Helvetica"),
        "HeBo" => Some("Helvetica-Bold"),
        "TiRo" => Some("Times-Roman"),
        "TiBo" => Some("Times-Bold"),
        "Cour" => Some("Courier"),
        "CoBo" => Some("Courier-Bold"),
        _ => None,
    };
    let base = from_resources.or_else(|| conventional.map(str::to_string));
    match base {
        Some(b)
            if !b.starts_with("Symbol")
                && !b.starts_with("ZapfDingbats")
                && crate::fonts::font_dict::standard14_width(&b, b'A').is_some() =>
        {
            b
        },
        _ => {
            super::page_renderer::report_skipped(format!(
                "{what} without an appearance names the font /{name} in its /DA, which is not \
                 a standard text font here; its text is set in Helvetica"
            ));
            "Helvetica".to_string()
        },
    }
}

/// The `/DA` font of a note, when it is a font of the default resources that is
/// not a standard Type 1 font and can be used as declared: a simple font
/// (Type 1, MMType1, TrueType, embedded or not) or a composite font, with the
/// font as parsed. Its name, its dictionary, and the parsed font. `None` for a
/// standard font (set by [`da_base_font`]), a Type 3 font, or a name the
/// default resources do not define.
fn declared_da_font(
    da: &str,
    font_of: &dyn Fn(&str) -> Option<(Object, Option<crate::fonts::FontInfo>)>,
) -> Option<(String, Object, crate::fonts::FontInfo)> {
    let name = da_font_name(da)?;
    let (dict, info) = font_of(name)?;
    let info = info?;
    let d = dict.as_dict()?;
    let subtype = d.get("Subtype").and_then(Object::as_name)?;
    let standard = subtype == "Type1"
        && !d.contains_key("FontDescriptor")
        && d.get("BaseFont")
            .and_then(Object::as_name)
            .is_some_and(|b| crate::fonts::font_dict::standard14_width(b, b'A').is_some());
    if standard || !matches!(subtype, "Type1" | "MMType1" | "TrueType" | "Type0") {
        return None;
    }
    Some((name.to_string(), dict, info))
}

/// The font name of a `/DA` string's `Tf` operator, without its slash.
fn da_font_name(da: &str) -> Option<&str> {
    let tokens: Vec<&str> = da.split_whitespace().collect();
    tokens
        .iter()
        .position(|t| *t == "Tf")
        .and_then(|i| i.checked_sub(2))
        .and_then(|i| tokens.get(i).copied())
        .and_then(|t| t.strip_prefix('/'))
}

/// False, with a warning, when no character of `text` can be shown in
/// Helvetica: painting an empty string would hide that the text is missing.
/// Text that is only in part outside WinAnsi is warned about and the rest is
/// painted.
fn encodable_or_warn(text: &str, what: &str) -> bool {
    let shown = text
        .chars()
        .any(|c| winansi_code(c).is_some_and(|b| b > b' '));
    if !all_encodable(text) {
        log::warn!(
            "a {what} without an appearance holds characters outside WinAnsi; \
             the Helvetica stand-in cannot show them"
        );
    }
    shown
}

/// True when every character of `s` that is not a break can be shown.
fn all_encodable(s: &str) -> bool {
    s.chars()
        .all(|c| matches!(c, '\r' | '\n') || winansi_code(c).is_some())
}

/// A string operand for `s`: each character as its WinAnsi code (not its
/// UTF-8 bytes), delimiters escaped, and codes of 0x80 and above written as
/// octal escapes so the stream text stays ASCII. A character the font has no
/// code for is left out; callers check [`all_encodable`] and report it.
fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match winansi_code(c) {
            Some(b'(') => out.push_str("\\("),
            Some(b')') => out.push_str("\\)"),
            Some(b'\\') => out.push_str("\\\\"),
            Some(code) if code >= 0x80 => {
                let _ = write!(out, "\\{code:03o}");
            },
            Some(code) if code >= 0x20 => out.push(code as char),
            _ => {},
        }
    }
    out
}

/// `text` broken into lines no wider than `max` at `size` in Helvetica, each
/// with its width, stopping after `max_lines`. Lines break at spaces; a word
/// wider than a line (a script written without spaces, a long address) is
/// broken between characters. Each character is measured once, so the work is
/// linear in the text however wide the box.
#[cfg(test)]
fn wrap_helvetica(text: &str, size: f32, max: f32, max_lines: usize) -> Vec<(String, f32)> {
    wrap_in("Helvetica", text, size, max, max_lines)
}

/// [`wrap_helvetica`], measured in the standard font `base`.
fn wrap_in(base: &str, text: &str, size: f32, max: f32, max_lines: usize) -> Vec<(String, f32)> {
    wrap_by(&|c| advance_in(base, c), text, size, max, max_lines)
}

/// [`wrap_in`], each character measured by `advance_1000` (its advance in
/// 1000-unit em).
fn wrap_by(
    advance_1000: &dyn Fn(char) -> f32,
    text: &str,
    size: f32,
    max: f32,
    max_lines: usize,
) -> Vec<(String, f32)> {
    let advance = |c: char| -> f32 { advance_1000(c) * size / 1000.0 };
    let space = advance(' ');
    let mut lines = Vec::new();
    for paragraph in text.split(['\r', '\n']) {
        let (mut line, mut line_width) = (String::new(), 0.0f32);
        for word in paragraph.split(' ') {
            if lines.len() >= max_lines {
                return lines;
            }
            let word_width: f32 = word.chars().map(advance).sum();
            if !line.is_empty() && line_width + space + word_width > max {
                lines.push((std::mem::take(&mut line), line_width));
                line_width = 0.0;
                if lines.len() >= max_lines {
                    return lines;
                }
            }
            if !line.is_empty() {
                line.push(' ');
                line_width += space;
            }
            if word_width <= max {
                line.push_str(word);
                line_width += word_width;
                continue;
            }
            for c in word.chars() {
                let a = advance(c);
                if !line.is_empty() && line_width + a > max {
                    lines.push((std::mem::take(&mut line), line_width));
                    line_width = 0.0;
                    if lines.len() >= max_lines {
                        return lines;
                    }
                }
                line.push(c);
                line_width += a;
            }
        }
        if lines.len() >= max_lines {
            return lines;
        }
        lines.push((line, line_width));
    }
    lines
}

/// A line ending (Table 176) drawn at `tip`, pointing away from `from`.
/// Closed shapes are filled with the interior colour when `filled`.
fn line_ending(style: &str, tip: [f32; 2], from: [f32; 2], width: f32, filled: bool) -> String {
    let (dx, dy) = (tip[0] - from[0], tip[1] - from[1]);
    let len = dx.hypot(dy);
    if len <= 0.0 || style == "None" {
        return String::new();
    }
    let (ux, uy) = (dx / len, dy / len);
    let (px, py) = (-uy, ux);
    let size = (width * 5.0).max(9.0);
    let at = |along: f32, across: f32| {
        format!(
            "{} {}",
            num(tip[0] + ux * along + px * across),
            num(tip[1] + uy * along + py * across)
        )
    };
    let close = if filled { "b" } else { "s" };
    match style {
        "OpenArrow" => format!(
            "{} m {} l {} l S\n",
            at(-size, size / 2.0),
            at(0.0, 0.0),
            at(-size, -size / 2.0)
        ),
        "ClosedArrow" => format!(
            "{} m {} l {} l h {close}\n",
            at(-size, size / 2.0),
            at(0.0, 0.0),
            at(-size, -size / 2.0)
        ),
        "ROpenArrow" => {
            format!("{} m {} l {} l S\n", at(size, size / 2.0), at(0.0, 0.0), at(size, -size / 2.0))
        },
        "RClosedArrow" => format!(
            "{} m {} l {} l h {close}\n",
            at(size, size / 2.0),
            at(0.0, 0.0),
            at(size, -size / 2.0)
        ),
        "Square" => format!(
            "{} m {} l {} l {} l h {close}\n",
            at(-size / 2.0, -size / 2.0),
            at(size / 2.0, -size / 2.0),
            at(size / 2.0, size / 2.0),
            at(-size / 2.0, size / 2.0)
        ),
        "Diamond" => format!(
            "{} m {} l {} l {} l h {close}\n",
            at(-size / 2.0, 0.0),
            at(0.0, -size / 2.0),
            at(size / 2.0, 0.0),
            at(0.0, size / 2.0)
        ),
        "Circle" => {
            // Four Bézier quarter-arcs.
            let r = size / 2.0;
            let k = 0.552_284_8 * r;
            let (cx, cy) = (tip[0], tip[1]);
            format!(
                "{} {} m {} {} {} {} {} {} c {} {} {} {} {} {} c {} {} {} {} {} {} c {} {} {} {} {} {} c h {close}\n",
                num(cx + r), num(cy),
                num(cx + r), num(cy + k), num(cx + k), num(cy + r), num(cx), num(cy + r),
                num(cx - k), num(cy + r), num(cx - r), num(cy + k), num(cx - r), num(cy),
                num(cx - r), num(cy - k), num(cx - k), num(cy - r), num(cx), num(cy - r),
                num(cx + k), num(cy - r), num(cx + r), num(cy - k), num(cx + r), num(cy),
            )
        },
        "Butt" => format!("{} m {} l S\n", at(0.0, size / 2.0), at(0.0, -size / 2.0)),
        "Slash" => {
            format!("{} m {} l S\n", at(-size / 4.0, -size / 2.0), at(size / 4.0, size / 2.0))
        },
        _ => String::new(),
    }
}

/// A line annotation's leader lines (Table 175 `/LL`, `/LLE`, `/LLO`; Figure
/// 60).
///
/// With `/LL` present, `/L` "shall represent the endpoints of the leader lines
/// rather than the endpoints of the line itself". Each leader line starts
/// `LLO` (the leader line offset, "empty space between the endpoints of the
/// annotation and the beginning of the leader lines") from its `/L` point and
/// runs `|LL|` perpendicular to the line to the line proper, then `LLE`
/// beyond it (the extension, "180 degrees from the leader lines" as seen from
/// the line proper). The line proper joins the two leader lines there, so it
/// sits `LLO + |LL|` from `/L`.
#[derive(Debug, Clone, PartialEq)]
struct Leaders {
    /// The line proper's endpoints.
    line_start: [f32; 2],
    line_end: [f32; 2],
    /// Each leader line, from its start (after the offset) to its end
    /// (past the line proper by the extension).
    lines: [[[f32; 2]; 2]; 2],
}

impl Leaders {
    /// The leader geometry for the line from `a` to `b`, or `None` when the
    /// annotation has no leader lines (`/LL` absent or 0) or the line has no
    /// length to be perpendicular to.
    fn of(
        dict: &HashMap<String, Object>,
        resolve: &dyn Fn(&Object) -> Option<Object>,
        a: [f32; 2],
        b: [f32; 2],
    ) -> Option<Self> {
        let entry = |key: &str| {
            dict.get(key)
                .and_then(|o| resolve_value(o, resolve))
                .and_then(|o| number(&o))
                .filter(|v| v.is_finite())
        };
        let ll = entry("LL").unwrap_or(0.0);
        if ll == 0.0 {
            return None;
        }
        let lle = entry("LLE").unwrap_or(0.0).max(0.0);
        let llo = entry("LLO").unwrap_or(0.0).max(0.0);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = dx.hypot(dy);
        if len <= 0.0 || !len.is_finite() {
            return None;
        }
        // The side the leaders take. Table 175 says a positive /LL puts them
        // "in the direction that is clockwise when traversing the line from
        // its starting point to its ending point", which read in y-up user
        // space is below a left-to-right line. Acrobat and PDFBox draw a
        // positive /LL on the +y side of the line rotated to +x — above a
        // left-to-right line — and files are written for them, so that is
        // the convention followed: the perpendicular (-dy, dx) for positive
        // /LL, the opposite side for negative.
        let side = ll.signum();
        let (px, py) = (-dy / len * side, dx / len * side);
        let at = |p: [f32; 2], d: f32| [p[0] + px * d, p[1] + py * d];
        let line = llo + ll.abs();
        let reach = line + lle;
        Some(Self {
            line_start: at(a, line),
            line_end: at(b, line),
            lines: [[at(a, llo), at(a, reach)], [at(b, llo), at(b, reach)]],
        })
    }

    /// The two leader lines as stroked path operators.
    fn strokes(&self) -> String {
        let mut s = String::new();
        for [from, to] in &self.lines {
            let _ =
                write!(s, "{} {} m {} {} l ", num(from[0]), num(from[1]), num(to[0]), num(to[1]));
        }
        s.push_str("S\n");
        s
    }
}

/// The label a named stamp prints (Table 181), as a string operand: the
/// standard names spelt out in capitals, any other name as it is written.
fn stamp_label(name: &str) -> Option<String> {
    let label = crate::annotations::stamp_label(name)?;
    Some(
        label
            .replace('\\', "\\\\")
            .replace('(', "\\(")
            .replace(')', "\\)"),
    )
}

/// A text annotation's icon (Table 172) in the unit square, filled and
/// stroked with the current colours.
fn text_icon(name: &str) -> &'static str {
    match name {
        "Comment" => {
            "0.04 w 0.1 0.35 m 0.1 0.9 l 0.9 0.9 l 0.9 0.35 l 0.45 0.35 l 0.25 0.12 l \
                      0.3 0.35 l h B\n"
        },
        "Key" => "0.04 w 0.3 0.6 0.25 0.25 re B 0.55 0.72 m 0.9 0.72 l 0.9 0.6 l S\n",
        "Help" => {
            "0.04 w 0.1 0.1 0.8 0.8 re B 0.38 0.62 m 0.38 0.75 0.62 0.75 0.62 0.62 c \
                   0.62 0.52 0.5 0.5 0.5 0.4 c S 0.47 0.2 0.06 0.08 re f\n"
        },
        "NewParagraph" => "0.04 w 0.5 0.9 m 0.15 0.35 l 0.85 0.35 l h B 0.2 0.1 0.6 0.12 re B\n",
        "Paragraph" => {
            "0.04 w 0.15 0.1 0.7 0.8 re B 0 g 0.35 0.55 0.15 0.25 re f \
                        0.45 0.2 0.07 0.6 re f 0.6 0.2 0.07 0.6 re f\n"
        },
        "Insert" => "0.04 w 0.1 0.1 m 0.5 0.9 l 0.9 0.1 l 0.75 0.1 l 0.5 0.6 l 0.25 0.1 l h B\n",
        // Note, and any name a reader does not know.
        _ => {
            "0.04 w 0.15 0.1 0.7 0.8 re B 0.25 0.7 m 0.75 0.7 l 0.25 0.55 m 0.75 0.55 l \
              0.25 0.4 m 0.75 0.4 l 0.25 0.25 m 0.6 0.25 l S\n"
        },
    }
}

/// A file attachment's icon (Table 184) in the unit square.
fn attachment_icon(name: &str) -> &'static str {
    match name {
        "Graph" => {
            "0.06 w 0.1 0.9 m 0.1 0.1 l 0.9 0.1 l S 0.2 0.15 0.15 0.3 re f \
                    0.45 0.15 0.15 0.55 re f 0.7 0.15 0.15 0.7 re f\n"
        },
        "Paperclip" => {
            "0.07 w 0.35 0.2 m 0.35 0.75 l 0.35 0.9 0.65 0.9 0.65 0.75 c 0.65 0.15 l \
                        0.65 0.0 0.25 0.0 0.25 0.15 c 0.25 0.7 l 0.5 0.7 m 0.5 0.25 l S\n"
        },
        "Tag" => {
            "0.06 w 0.1 0.35 m 0.1 0.65 l 0.6 0.9 l 0.9 0.9 l 0.9 0.1 l 0.6 0.1 l h S \
                  0.7 0.45 0.1 0.1 re f\n"
        },
        // PushPin, and any name a reader does not know.
        _ => "0.06 w 0.3 0.55 0.4 0.35 re f 0.5 0.55 m 0.5 0.05 l S 0.2 0.55 m 0.8 0.55 l S\n",
    }
}

/// A caret (Table 180) in the unit square, with a paragraph symbol above it
/// when `paragraph`.
fn caret_icon(paragraph: bool) -> &'static str {
    if paragraph {
        "0.05 w 0.1 0.0 m 0.5 0.35 l 0.9 0.0 l 0.7 0.0 l 0.5 0.18 l 0.3 0.0 l h f \
         0.35 0.65 0.15 0.2 re f 0.45 0.4 0.07 0.55 re f 0.6 0.4 0.07 0.55 re f\n"
    } else {
        "0.05 w 0.1 0.0 m 0.5 0.8 l 0.9 0.0 l 0.7 0.0 l 0.5 0.4 l 0.3 0.0 l h f\n"
    }
}

/// An annotation colour (Table 164 `/C`, Table 177 `/IC`): 0 components is
/// transparent, 1 grey, 3 RGB, 4 CMYK.
#[derive(Debug, Clone, PartialEq)]
enum Colour {
    Transparent,
    Gray(f32),
    Rgb(f32, f32, f32),
    Cmyk(f32, f32, f32, f32),
}

#[derive(Clone, Copy)]
enum Paint {
    Fill,
    Stroke,
}

impl Colour {
    /// The colour an entry names; `None` when the entry is absent. An empty
    /// array is transparent (Table 164).
    fn from_entry(
        entry: Option<&Object>,
        resolve: &dyn Fn(&Object) -> Option<Object>,
    ) -> Option<Self> {
        let comps = numbers(Some(entry?), resolve).unwrap_or_default();
        Some(match comps[..] {
            [g] => Colour::Gray(g),
            [r, g, b] => Colour::Rgb(r, g, b),
            [c, m, y, k] => Colour::Cmyk(c, m, y, k),
            _ => Colour::Transparent,
        })
    }

    fn paints(&self) -> bool {
        !matches!(self, Colour::Transparent)
    }

    /// The colour-setting operator, or nothing for a transparent colour.
    fn operator(&self, paint: Paint) -> String {
        let (lower, upper) = match self {
            Colour::Transparent => return String::new(),
            Colour::Gray(g) => (format!("{} g", num(*g)), format!("{} G", num(*g))),
            Colour::Rgb(r, g, b) => (
                format!("{} {} {} rg", num(*r), num(*g), num(*b)),
                format!("{} {} {} RG", num(*r), num(*g), num(*b)),
            ),
            Colour::Cmyk(c, m, y, k) => (
                format!("{} {} {} {} k", num(*c), num(*m), num(*y), num(*k)),
                format!("{} {} {} {} K", num(*c), num(*m), num(*y), num(*k)),
            ),
        };
        match paint {
            Paint::Fill => lower + "\n",
            Paint::Stroke => upper + "\n",
        }
    }
}

/// The path-painting operator for the requested fill and stroke, or `None`
/// when neither paints.
fn paint_operator(stroke: bool, fill: bool) -> Option<&'static str> {
    match (stroke, fill) {
        (true, true) => Some("b"),
        (true, false) => Some("s"),
        (false, true) => Some("f"),
        (false, false) => None,
    }
}

/// The side of a text annotation's icon drawn without an appearance, in
/// points: the size readers give the note icon (about 20 pt), which keeps its
/// size as the page zooms (§12.5.6.4).
const NOTE_ICON_SIDE: f32 = 20.0;

/// Table 166 `/BS /W` (default 1: with `/BS`, `/Border` is ignored, Table
/// 164), else `/Border`'s third element, else 1.
fn border_width(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> f32 {
    if let Some(bs) = dict.get("BS").and_then(|o| resolve_value(o, resolve)) {
        return bs
            .as_dict()
            .and_then(|d| d.get("W"))
            .and_then(number)
            .unwrap_or(1.0);
    }
    if let Some(border) = dict.get("Border").and_then(|o| resolve_value(o, resolve)) {
        if let Some(w) = border.as_array().and_then(|a| a.get(2)).and_then(number) {
            return w;
        }
    }
    1.0
}

/// A `d` operator for the annotation's dash: Table 166 `/BS /D` when the
/// style is `/D`, else Table 164 `/Border`'s fourth element.
fn dash_operator(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> String {
    let dash = if let Some(bs) = dict.get("BS").and_then(|o| resolve_value(o, resolve)) {
        let bs = bs.as_dict();
        match bs.and_then(|d| d.get("S")).and_then(Object::as_name) {
            Some("D") => bs
                .and_then(|d| numbers(d.get("D"), resolve))
                .unwrap_or_else(|| vec![3.0]),
            _ => return String::new(),
        }
    } else {
        match dict.get("Border").and_then(|o| resolve_value(o, resolve)) {
            Some(border) => match border.as_array().and_then(|a| a.get(3)) {
                Some(d) => numbers(Some(d), resolve).unwrap_or_default(),
                None => return String::new(),
            },
            None => return String::new(),
        }
    };
    if dash.is_empty() || dash.iter().any(|&d| d < 0.0) || dash.iter().all(|&d| d == 0.0) {
        return String::new();
    }
    let parts: Vec<String> = dash.iter().map(|&d| num(d)).collect();
    format!("[{}] 0 d\n", parts.join(" "))
}

/// Four Bézier arcs approximating the ellipse inscribed in the box.
/// Table 166 `/BS /S`: the border style's name, `S` (solid) when absent.
fn border_style(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> String {
    dict.get("BS")
        .and_then(|o| resolve_value(o, resolve))
        .and_then(|bs| bs.as_dict()?.get("S")?.as_name().map(str::to_string))
        .unwrap_or_else(|| "S".to_string())
}

/// Table 164: the corner radii `/Border` gives (its first two numbers), when
/// there is no `/BS` (which takes precedence) and either is above zero.
fn border_radii(
    dict: &HashMap<String, Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> Option<(f32, f32)> {
    if dict.contains_key("BS") {
        return None;
    }
    let border = numbers(dict.get("Border"), resolve)?;
    let (rx, ry) = (*border.first()?, *border.get(1)?);
    (rx.is_finite() && ry.is_finite() && (rx > 0.0 || ry > 0.0))
        .then_some((rx.max(0.0), ry.max(0.0)))
}

/// A closed rectangle with elliptical corners of radii `rx`, `ry` (each at
/// most half the side), as Bézier quarter arcs.
fn rounded_rect_path(x0: f32, y0: f32, x1: f32, y1: f32, rx: f32, ry: f32) -> String {
    const K: f32 = 0.552_284_8;
    let rx = rx.min((x1 - x0) / 2.0);
    let ry = ry.min((y1 - y0) / 2.0);
    let (kx, ky) = (rx * K, ry * K);
    let mut p = String::new();
    let _ = write!(p, "{} {} m ", num(x0 + rx), num(y0));
    let _ = write!(p, "{} {} l ", num(x1 - rx), num(y0));
    let _ = write!(
        p,
        "{} {} {} {} {} {} c ",
        num(x1 - rx + kx),
        num(y0),
        num(x1),
        num(y0 + ry - ky),
        num(x1),
        num(y0 + ry)
    );
    let _ = write!(p, "{} {} l ", num(x1), num(y1 - ry));
    let _ = write!(
        p,
        "{} {} {} {} {} {} c ",
        num(x1),
        num(y1 - ry + ky),
        num(x1 - rx + kx),
        num(y1),
        num(x1 - rx),
        num(y1)
    );
    let _ = write!(p, "{} {} l ", num(x0 + rx), num(y1));
    let _ = write!(
        p,
        "{} {} {} {} {} {} c ",
        num(x0 + rx - kx),
        num(y1),
        num(x0),
        num(y1 - ry + ky),
        num(x0),
        num(y1 - ry)
    );
    let _ = write!(p, "{} {} l ", num(x0), num(y0 + ry));
    let _ = write!(
        p,
        "{} {} {} {} {} {} c h",
        num(x0),
        num(y0 + ry - ky),
        num(x0 + rx - kx),
        num(y0),
        num(x0 + rx),
        num(y0)
    );
    p
}

fn ellipse_path(x0: f32, y0: f32, x1: f32, y1: f32) -> String {
    const KAPPA: f32 = 0.552_284_8;
    let (rx, ry) = ((x1 - x0) / 2.0, (y1 - y0) / 2.0);
    let (cx, cy) = (x0 + rx, y0 + ry);
    let (kx, ky) = (rx * KAPPA, ry * KAPPA);
    let mut s = String::new();
    let _ = write!(s, "{} {} m", num(cx + rx), num(cy));
    let _ = write!(
        s,
        " {} {} {} {} {} {} c",
        num(cx + rx),
        num(cy + ky),
        num(cx + kx),
        num(cy + ry),
        num(cx),
        num(cy + ry)
    );
    let _ = write!(
        s,
        " {} {} {} {} {} {} c",
        num(cx - kx),
        num(cy + ry),
        num(cx - rx),
        num(cy + ky),
        num(cx - rx),
        num(cy)
    );
    let _ = write!(
        s,
        " {} {} {} {} {} {} c",
        num(cx - rx),
        num(cy - ky),
        num(cx - kx),
        num(cy - ry),
        num(cx),
        num(cy - ry)
    );
    let _ = write!(
        s,
        " {} {} {} {} {} {} c",
        num(cx + kx),
        num(cy - ry),
        num(cx + rx),
        num(cy - ky),
        num(cx + rx),
        num(cy)
    );
    s
}

fn resolve_value(obj: &Object, resolve: &dyn Fn(&Object) -> Option<Object>) -> Option<Object> {
    match obj {
        Object::Reference(_) => resolve(obj),
        other => Some(other.clone()),
    }
}

fn number(obj: &Object) -> Option<f32> {
    obj.as_real()
        .map(|v| v as f32)
        .or_else(|| obj.as_integer().map(|v| v as f32))
}

/// The numbers of an array entry, resolving the array and its elements.
fn numbers(
    entry: Option<&Object>,
    resolve: &dyn Fn(&Object) -> Option<Object>,
) -> Option<Vec<f32>> {
    let arr = resolve_value(entry?, resolve)?;
    let arr = arr.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let v = resolve_value(item, resolve)?;
        out.push(number(&v)?);
    }
    Some(out)
}

/// `/Rect` with its corners ordered (§12.5.2: any two diagonally opposite
/// corners may be given), or `None` when it is not four numbers.
fn normalised_rect(rect: &[f32]) -> Option<[f32; 4]> {
    if rect.len() != 4 {
        return None;
    }
    Some([
        rect[0].min(rect[2]),
        rect[1].min(rect[3]),
        rect[0].max(rect[2]),
        rect[1].max(rect[3]),
    ])
}

/// A number for a content stream: as short as it is exact to 1/10000.
fn num(v: f32) -> String {
    let s = format!("{v:.4}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" || s == "-0" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(_: &Object) -> Option<Object> {
        None
    }

    fn dict(entries: &[(&str, Object)]) -> HashMap<String, Object> {
        entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    fn reals(v: &[f32]) -> Object {
        Object::Array(v.iter().map(|&x| Object::Real(x as f64)).collect())
    }

    fn content(d: &HashMap<String, Object>) -> String {
        String::from_utf8(synthesise(d, &direct).expect("synthesised").content).unwrap()
    }

    /// Table 164: a link border is stroked inside /Rect in /C at its width;
    /// with no colour there is no border.
    #[test]
    fn test_link_border_is_stroked_inside_its_rect_in_its_colour() {
        let link = |c: Option<Object>| {
            let mut d = dict(&[
                ("Subtype", Object::Name("Link".into())),
                ("Rect", reals(&[100.0, 400.0, 220.0, 420.0])),
                ("Border", reals(&[0.0, 0.0, 2.0])),
            ]);
            if let Some(c) = c {
                d.insert("C".to_string(), c);
            }
            d
        };
        let c = content(&link(Some(reals(&[1.0, 0.0, 0.0]))));
        assert!(c.contains("1 0 0 RG\n") && c.contains("2 w\n"), "{c}");
        assert!(c.contains("101 401 118 18 re S"), "{c}");
        assert!(synthesise(&link(None), &direct).is_none());
    }

    /// A link border at least as wide as the rectangle's smaller side
    /// outlines nothing: stroked inside the rectangle it would spill over
    /// the page around it.
    #[test]
    fn test_a_link_border_wider_than_its_rect_draws_nothing() {
        let link = dict(&[
            ("Subtype", Object::Name("Link".into())),
            ("Rect", reals(&[5.0, 25.0, 155.0, 45.0])),
            ("Border", reals(&[0.0, 0.0, 112.0])),
            ("C", reals(&[0.0, 0.0, 1.0])),
        ]);
        assert!(synthesise(&link, &direct).is_none());
    }

    /// §12.5.6.4: a note's icon keeps its size at the top-left of a large
    /// /Rect instead of filling it.
    #[test]
    fn test_a_note_icon_keeps_its_size_in_a_large_rect() {
        let note = dict(&[
            ("Subtype", Object::Name("Text".into())),
            ("Rect", reals(&[0.0, 0.0, 612.0, 792.0])),
        ]);
        let c = content(&note);
        assert!(c.contains("q 20 0 0 20 0 772 cm"), "{c}");
    }

    /// Tables 172 and 181: a note draws its icon; a named stamp prints its
    /// label through a font resource.
    #[test]
    fn test_note_and_stamp_draw_their_standard_appearance() {
        let note = dict(&[
            ("Subtype", Object::Name("Text".into())),
            ("Rect", reals(&[0.0, 0.0, 20.0, 20.0])),
        ]);
        assert!(content(&note).contains(" cm\n0.04 w"), "{}", content(&note));
        let stamp = dict(&[
            ("Subtype", Object::Name("Stamp".into())),
            ("Name", Object::Name("NotApproved".into())),
            ("Rect", reals(&[0.0, 0.0, 200.0, 60.0])),
        ]);
        let appearance = synthesise(&stamp, &direct).unwrap();
        let c = String::from_utf8(appearance.content).unwrap();
        assert!(c.contains("(NOT APPROVED) Tj"), "{c}");
        let resources = appearance
            .form_dict
            .get("Resources")
            .unwrap()
            .as_dict()
            .unwrap();
        assert!(resources
            .get("Font")
            .and_then(|f| f.as_dict())
            .is_some_and(|f| f.contains_key("F0")));
    }

    /// Table 185: a sound shows Speaker by default; Table 295: a movie
    /// without a poster image draws nothing.
    #[test]
    fn test_sound_icon_and_movie_without_poster() {
        let sound = dict(&[
            ("Subtype", Object::Name("Sound".into())),
            ("Rect", reals(&[0.0, 0.0, 20.0, 20.0])),
        ]);
        assert!(content(&sound).contains("0.55 0.85 l"), "{}", content(&sound));
        let movie = dict(&[
            ("Subtype", Object::Name("Movie".into())),
            ("Rect", reals(&[0.0, 0.0, 20.0, 20.0])),
            (
                "Movie",
                Object::Dictionary(HashMap::from([("Poster".to_string(), Object::Boolean(true))])),
            ),
        ]);
        assert!(synthesise(&movie, &direct).is_none());
    }

    /// /DA gives the font size and the colour operator; black and no size
    /// when it names none.
    #[test]
    fn test_parse_da_reads_size_and_colour() {
        assert_eq!(
            crate::annotations::parse_da("/Helv 18 Tf 1 0 0 rg"),
            (18.0, "1 0 0 rg".to_string())
        );
        assert_eq!(crate::annotations::parse_da("0.5 g /F1 9 Tf"), (9.0, "0.5 g".to_string()));
        assert_eq!(crate::annotations::parse_da(""), (0.0, "0 g".to_string()));
    }

    /// Words wrap at the width, measured in Helvetica.
    #[test]
    fn test_wrap_helvetica_breaks_between_words() {
        // "Hello" is 2.278 em; at 10 pt two words do not fit in 30 pt.
        let lines = wrap_helvetica("Hello Hello", 10.0, 30.0, 10);
        assert_eq!(lines.len(), 2);
        assert!((lines[0].1 - 22.78).abs() < 0.01, "{lines:?}");
        assert_eq!(wrap_helvetica("Hello Hello", 10.0, 100.0, 10).len(), 1);
        // Laid out only as far as asked.
        assert_eq!(wrap_helvetica(&"a ".repeat(1000), 10.0, 5.0, 3).len(), 3);
    }

    /// A closed arrow ends at the tip and is filled when asked; None draws
    /// nothing.
    #[test]
    fn test_line_ending_shapes() {
        let arrow = line_ending("ClosedArrow", [100.0, 0.0], [0.0, 0.0], 1.0, true);
        assert!(arrow.contains(" 100 0 l ") && arrow.trim_end().ends_with('b'), "{arrow}");
        assert!(line_ending("None", [100.0, 0.0], [0.0, 0.0], 1.0, true).is_empty());
        assert!(line_ending("OpenArrow", [1.0, 1.0], [1.0, 1.0], 1.0, false).is_empty());
    }

    #[test]
    fn test_square_is_filled_and_stroked_inside_its_rect() {
        let d = dict(&[
            ("Subtype", Object::Name("Square".into())),
            ("Rect", reals(&[50.0, 50.0, 150.0, 150.0])),
            ("C", reals(&[1.0, 0.0, 0.0])),
            ("IC", reals(&[1.0, 1.0, 0.0])),
            ("Border", reals(&[0.0, 0.0, 4.0])),
        ]);
        let c = content(&d);
        assert!(c.contains("1 1 0 rg\n"), "{c}");
        assert!(c.contains("1 0 0 RG\n"), "{c}");
        assert!(c.contains("4 w\n"), "{c}");
        assert!(c.contains("52 52 96 96 re b\n"), "{c}");
    }

    #[test]
    fn test_circle_is_four_arcs_inside_its_rect() {
        let d = dict(&[
            ("Subtype", Object::Name("Circle".into())),
            ("Rect", reals(&[0.0, 0.0, 100.0, 50.0])),
            ("IC", reals(&[0.0, 0.0, 1.0])),
            ("Border", reals(&[0.0, 0.0, 2.0])),
        ]);
        let c = content(&d);
        // Deflated by 1: centre (50, 25), radii 49 and 24; four `c` then `b`.
        assert!(c.contains("99 25 m 99 "), "{c}");
        assert_eq!(c.matches(" c").count(), 4, "{c}");
        assert!(c.ends_with(" c b\n"), "{c}");
    }

    #[test]
    fn test_no_border_width_means_fill_only() {
        let d = dict(&[
            ("Subtype", Object::Name("Square".into())),
            ("Rect", reals(&[0.0, 0.0, 10.0, 10.0])),
            ("IC", reals(&[1.0, 0.0, 0.0])),
            ("Border", reals(&[0.0, 0.0, -1.0])),
        ]);
        let c = content(&d);
        assert!(c.contains("0 0 10 10 re f\n"), "{c}");
    }

    #[test]
    fn test_nothing_to_paint_is_no_appearance() {
        // Transparent stroke (empty /C) and no interior.
        let d = dict(&[
            ("Subtype", Object::Name("Circle".into())),
            ("Rect", reals(&[0.0, 0.0, 10.0, 10.0])),
            ("C", reals(&[])),
        ]);
        assert!(synthesise(&d, &direct).is_none());
        // An unknown subtype.
        let d = dict(&[
            ("Subtype", Object::Name("Popup".into())),
            ("Rect", reals(&[0.0, 0.0, 10.0, 10.0])),
        ]);
        assert!(synthesise(&d, &direct).is_none());
    }

    #[test]
    fn test_border_width_prefers_bs_then_border_then_one() {
        let mut bs = HashMap::new();
        bs.insert("W".to_string(), Object::Integer(3));
        let d = dict(&[
            ("BS", Object::Dictionary(bs)),
            ("Border", reals(&[0.0, 0.0, 7.0])),
        ]);
        assert_eq!(border_width(&d, &direct), 3.0);
        let d = dict(&[("Border", reals(&[0.0, 0.0, 7.0]))]);
        assert_eq!(border_width(&d, &direct), 7.0);
        assert_eq!(border_width(&dict(&[]), &direct), 1.0);
    }

    #[test]
    fn test_dash_comes_from_bs_d_or_border_fourth_element() {
        let mut bs = HashMap::new();
        bs.insert("S".to_string(), Object::Name("D".into()));
        bs.insert("D".to_string(), reals(&[3.0, 2.0]));
        assert_eq!(dash_operator(&dict(&[("BS", Object::Dictionary(bs))]), &direct), "[3 2] 0 d\n");
        let border = Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(5),
            reals(&[3.0]),
        ]);
        assert_eq!(dash_operator(&dict(&[("Border", border)]), &direct), "[3] 0 d\n");
        assert_eq!(dash_operator(&dict(&[("Border", reals(&[0.0, 0.0, 5.0]))]), &direct), "");
    }

    #[test]
    fn test_underline_strikeout_and_squiggly_marks_sit_at_fixed_offsets_in_the_quad() {
        let quad = reals(&[40.0, 120.0, 160.0, 120.0, 40.0, 100.0, 160.0, 100.0]);
        let base = |sub: &str| {
            dict(&[
                ("Subtype", Object::Name(sub.into())),
                ("Rect", reals(&[40.0, 100.0, 160.0, 120.0])),
                ("QuadPoints", quad.clone()),
                ("C", reals(&[0.0])),
            ])
        };
        assert!(content(&base("Underline")).contains("40 101 120 1 re f\n"));
        assert!(content(&base("StrikeOut")).contains("40 110 m 160 110 l S\n"));
        let squiggly = content(&base("Squiggly"));
        assert!(squiggly.starts_with("/GS gs\n"), "{squiggly}");
        assert!(squiggly.contains("40 102 m 42 100 l 44 102 l"), "{squiggly}");
    }

    /// A rotated quadrilateral is marked along its own baseline edge, not as
    /// a level bar across its bounding box.
    #[test]
    fn test_an_underline_of_a_rotated_quad_follows_the_quad_baseline() {
        // 45 degrees: the first edge runs from (100, 100) to (170.7, 170.7).
        let quad = reals(&[100.0, 100.0, 170.7, 170.7, 92.9, 107.1, 163.6, 177.8]);
        let d = dict(&[
            ("Subtype", Object::Name("Underline".into())),
            ("Rect", reals(&[90.0, 100.0, 175.0, 180.0])),
            ("QuadPoints", quad),
            ("C", reals(&[0.0])),
        ]);
        let c = content(&d);
        assert!(c.contains("0.7071 0.7071 -0.7071 0.7071"), "{c}");
        assert!(c.contains(" 1 re f"), "{c}");
        assert!(c.contains("Q\n"), "{c}");
    }

    /// Table 175: with /LL the line proper is drawn LLO + |LL| away from the
    /// /L points, the leaders run from LLO out to LLE past it, and the line
    /// endings sit on the line proper, not at /L.
    #[test]
    fn test_a_line_with_leader_lines_is_drawn_away_from_its_l_points() {
        let d = dict(&[
            ("Subtype", Object::Name("Line".into())),
            ("Rect", reals(&[90.0, 90.0, 210.0, 140.0])),
            ("L", reals(&[100.0, 100.0, 200.0, 100.0])),
            ("LL", Object::Integer(20)),
            ("LLE", Object::Integer(5)),
            ("LLO", Object::Integer(2)),
            (
                "LE",
                Object::Array(vec![Object::Name("Butt".into()), Object::Name("None".into())]),
            ),
            ("C", reals(&[1.0, 0.0, 0.0])),
        ]);
        let c = content(&d);
        assert!(c.contains("100 122 m 200 122 l S\n"), "the line proper: {c}");
        assert!(!c.contains("100 100 m 200 100 l"), "no line between the /L points: {c}");
        assert!(
            c.contains("100 102 m 100 127 l 200 102 m 200 127 l S\n"),
            "the leader lines: {c}"
        );
        // The butt ending is across the line proper's start.
        assert!(c.contains("100 117.5 m 100 126.5 l S\n"), "the ending: {c}");

        // A negative /LL puts everything on the other side.
        let mut below = d.clone();
        below.insert("LL".to_string(), Object::Integer(-20));
        assert!(content(&below).contains("100 78 m 200 78 l S\n"), "{}", content(&below));

        // Without /LL the line is drawn between the /L points.
        let mut plain = d.clone();
        plain.remove("LL");
        assert!(content(&plain).contains("100 100 m 200 100 l S\n"), "{}", content(&plain));
    }

    #[test]
    fn test_ink_strokes_each_polyline() {
        let d = dict(&[
            ("Subtype", Object::Name("Ink".into())),
            ("Rect", reals(&[0.0, 0.0, 100.0, 100.0])),
            ("C", reals(&[0.0, 0.0, 1.0])),
            ("Border", reals(&[0.0, 0.0, 6.0])),
            (
                "InkList",
                Object::Array(vec![reals(&[10.0, 10.0, 90.0, 10.0]), reals(&[50.0, 50.0])]),
            ),
        ]);
        let c = content(&d);
        assert!(c.contains("6 w 1 J 1 j\n"), "{c}");
        assert!(c.contains("10 10 m 90 10 l S\n"), "{c}");
        assert!(c.contains("50 50 m 50 50 l S\n"), "a lone point is a dot: {c}");
    }

    #[test]
    fn test_opacity_lands_in_the_ext_g_state() {
        let d = dict(&[
            ("Subtype", Object::Name("Square".into())),
            ("Rect", reals(&[0.0, 0.0, 10.0, 10.0])),
            ("IC", reals(&[1.0])),
            ("CA", Object::Real(0.3)),
        ]);
        let ap = synthesise(&d, &direct).unwrap();
        let gs = ap.form_dict["Resources"].as_dict().unwrap()["ExtGState"]
            .as_dict()
            .unwrap()["GS"]
            .as_dict()
            .unwrap()
            .clone();
        assert!((gs["CA"].as_real().unwrap() - 0.3).abs() < 1e-6);
        assert!((gs["ca"].as_real().unwrap() - 0.3).abs() < 1e-6);
    }

    fn free_text(contents: Object) -> HashMap<String, Object> {
        dict(&[
            ("Subtype", Object::Name("FreeText".into())),
            ("Rect", reals(&[0.0, 0.0, 100.0, 40.0])),
            ("Contents", contents),
            ("DA", Object::String(b"/Helv 10 Tf 0 g".to_vec())),
        ])
    }

    fn utf16(s: &str) -> Object {
        let mut b = vec![0xFE, 0xFF];
        for u in s.encode_utf16() {
            b.extend_from_slice(&u.to_be_bytes());
        }
        Object::String(b)
    }

    /// A show string holds character codes of the font's encoding, not UTF-8
    /// bytes: an accented letter is one code written as an octal escape.
    #[test]
    fn test_free_text_shows_a_latin_one_letter_as_its_single_winansi_code() {
        let c = content(&free_text(utf16("caf\u{e9}")));
        assert!(c.contains("(caf\\351) Tj"), "{c}");
    }

    /// Text the Helvetica stand-in cannot show is not stored as an empty
    /// string.
    #[test]
    fn test_free_text_with_no_showable_character_has_no_appearance() {
        assert!(synthesise(&free_text(utf16("\u{3a9}\u{5b57}")), &direct).is_none());
    }

    /// A note whose text cannot be shown still draws its border (Table 174
    /// /BS), and only the text is left out.
    #[test]
    fn test_free_text_with_no_showable_character_keeps_its_border() {
        let mut d = free_text(utf16("\u{3a9}\u{5b57}"));
        d.insert(
            "BS".to_string(),
            Object::Dictionary(HashMap::from([("W".to_string(), Object::Integer(2))])),
        );
        let c = content(&d);
        assert!(c.contains(" re S"), "{c}");
        assert!(!c.contains("Tj"), "{c}");
    }

    /// The font object a test's default-resources lookup returns for `name`.
    fn standard_font(base: &str) -> Object {
        Object::Dictionary(HashMap::from([
            ("Type".to_string(), Object::Name("Font".into())),
            ("Subtype".to_string(), Object::Name("Type1".into())),
            ("BaseFont".to_string(), Object::Name(base.into())),
        ]))
    }

    fn font_of_resource(
        name: &'static str,
        base: &'static str,
    ) -> impl Fn(&str) -> Option<(Object, Option<crate::fonts::FontInfo>)> {
        move |n: &str| (n == name).then(|| (standard_font(base), None))
    }

    fn base_font_of(ap: &SynthesisedAppearance) -> String {
        ap.form_dict["Resources"].as_dict().unwrap()["Font"]
            .as_dict()
            .unwrap()["F0"]
            .as_dict()
            .unwrap()["BaseFont"]
            .as_name()
            .unwrap()
            .to_string()
    }

    /// Table 174: the text is set in /DA's font. A /DA font that names a
    /// standard font in the form's default resources is the font the
    /// appearance uses, and its widths are what the lines are measured with.
    #[test]
    fn test_free_text_is_set_in_a_standard_da_font_from_the_default_resources() {
        let mut d = free_text(utf16("Mmm"));
        d.insert("DA".to_string(), Object::String(b"/Tx1 10 Tf 0 g".to_vec()));
        d.insert("Q".to_string(), Object::Integer(2));
        let times =
            synthesise_with_fonts(&d, &direct, &font_of_resource("Tx1", "Times-Roman")).unwrap();
        let helv =
            synthesise_with_fonts(&d, &direct, &font_of_resource("Tx1", "Helvetica")).unwrap();
        assert_eq!(base_font_of(&times), "Times-Roman");
        assert_eq!(base_font_of(&helv), "Helvetica");
        // Right-aligned at the right margin (2 + the 1 pt default border = 3 pt
        // in from x = 100): the text starts at 97 minus its width. From the AFM
        // widths: "Mmm" is 889 + 778 + 778 = 2445 units in Times-Roman (24.45 pt at
        // 10 pt) and 3 x 833 = 2499 in Helvetica (24.99 pt).
        let x_of = |ap: &SynthesisedAppearance| -> f32 {
            let c = String::from_utf8(ap.content.clone()).unwrap();
            let tm = c.lines().find(|l| l.contains(" Tm ")).unwrap().to_string();
            tm.split_whitespace().nth(4).unwrap().parse().unwrap()
        };
        assert!((x_of(&times) - 72.55).abs() < 0.02, "Times-Roman starts at {}", x_of(&times));
        assert!((x_of(&helv) - 72.01).abs() < 0.02, "Helvetica starts at {}", x_of(&helv));
    }

    /// A one-page document to parse font dictionaries against.
    fn blank_doc() -> crate::document::PdfDocument {
        let objects: [&[u8]; 3] = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] >>",
        ];
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let mut offs = Vec::new();
        for (i, b) in objects.iter().enumerate() {
            offs.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            pdf.extend_from_slice(b);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let x = pdf.len();
        pdf.extend_from_slice(b"xref\n0 4\n0000000000 65535 f \n");
        for o in &offs {
            pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n").as_bytes(),
        );
        crate::document::PdfDocument::from_bytes(pdf).unwrap()
    }

    /// A TrueType font of the default resources, WinAnsi-encoded, whose only
    /// glyphs are 'M' (code 77) and 'm' (code 109), each a full em wide.
    fn truetype_font() -> (Object, Option<crate::fonts::FontInfo>) {
        let dict = Object::Dictionary(HashMap::from([
            ("Type".to_string(), Object::Name("Font".into())),
            ("Subtype".to_string(), Object::Name("TrueType".into())),
            ("BaseFont".to_string(), Object::Name("ABCDEF+Sans".into())),
            ("Encoding".to_string(), Object::Name("WinAnsiEncoding".into())),
            ("FirstChar".to_string(), Object::Integer(77)),
            ("LastChar".to_string(), Object::Integer(109)),
            (
                "Widths".to_string(),
                Object::Array(
                    (77..=109)
                        .map(|c| Object::Integer(if c == 77 || c == 109 { 1000 } else { 0 }))
                        .collect(),
                ),
            ),
        ]));
        let info = crate::fonts::FontInfo::from_dict(&dict, &blank_doc()).ok();
        (dict, info)
    }

    /// Table 174, §12.7.3.3: a note whose /DA names a TrueType font of the
    /// default resources is set in that font, as declared: the appearance's
    /// font is that font's dictionary, the text is written in its codes and
    /// measured in its widths. "Mmm" at 10 pt in full-em glyphs is 30 pt wide,
    /// right-aligned at x = 97: it starts at 67.
    #[test]
    fn test_free_text_is_set_in_a_truetype_da_font_of_the_default_resources() {
        let mut d = free_text(utf16("Mmm"));
        d.insert("DA".to_string(), Object::String(b"/Tt 10 Tf 0 g".to_vec()));
        d.insert("Q".to_string(), Object::Integer(2));
        let ap = synthesise_with_fonts(&d, &direct, &|n| (n == "Tt").then(truetype_font)).unwrap();
        let font = &ap.form_dict["Resources"].as_dict().unwrap()["Font"]
            .as_dict()
            .unwrap()["F0"];
        let font = font.as_dict().unwrap();
        assert_eq!(font["Subtype"].as_name(), Some("TrueType"));
        assert_eq!(font["BaseFont"].as_name(), Some("ABCDEF+Sans"));
        let c = String::from_utf8(ap.content.clone()).unwrap();
        let tm = c.lines().find(|l| l.contains(" Tm ")).unwrap();
        let x: f32 = tm.split_whitespace().nth(4).unwrap().parse().unwrap();
        assert!((x - 67.0).abs() < 0.02, "starts at {x}: {tm}");
        assert!(tm.contains("(Mmm) Tj"), "{tm}");
    }

    /// A character the declared font has no glyph for is not drawn in another
    /// face: the note's text is refused, and the render says why. The border
    /// is still drawn.
    #[test]
    fn test_free_text_the_declared_font_cannot_show_is_refused_and_reported() {
        let _ = crate::extractors::warnings::drain_global_warnings();
        let mut d = free_text(utf16("Max"));
        d.insert("DA".to_string(), Object::String(b"/Tt 10 Tf 0 g".to_vec()));
        d.insert(
            "BS".to_string(),
            Object::Dictionary(HashMap::from([("W".to_string(), Object::Integer(2))])),
        );
        let ap = synthesise_with_fonts(&d, &direct, &|n| (n == "Tt").then(truetype_font)).unwrap();
        let c = String::from_utf8(ap.content.clone()).unwrap();
        assert!(c.contains(" re S") && !c.contains("Tj"), "{c}");
        let reported: Vec<String> = crate::extractors::warnings::drain_global_warnings()
            .into_iter()
            .map(|w| w.message)
            .collect();
        assert!(
            reported
                .iter()
                .any(|m| m.contains("/Tt") && m.contains("not drawn")),
            "{reported:?}"
        );
    }

    /// The conventional AcroForm font names need no default resources.
    #[test]
    fn test_free_text_in_a_conventional_font_name_needs_no_default_resources() {
        let mut d = free_text(utf16("Hello"));
        d.insert("DA".to_string(), Object::String(b"/TiBo 10 Tf 0 g".to_vec()));
        let ap = synthesise_with_fonts(&d, &direct, &|_| None).unwrap();
        assert_eq!(base_font_of(&ap), "Times-Bold");
        let helv = synthesise_with_fonts(&free_text(utf16("Hello")), &direct, &|_| None).unwrap();
        assert_eq!(base_font_of(&helv), "Helvetica");
    }

    /// A /DA font that is not a standard font here cannot be used: the note is
    /// set in Helvetica, and the substitution is reported, not silent.
    #[test]
    fn test_free_text_in_an_unavailable_da_font_is_set_in_helvetica_and_reported() {
        let _ = crate::extractors::warnings::drain_global_warnings();
        let mut d = free_text(utf16("Hello"));
        d.insert("DA".to_string(), Object::String(b"/Fancy 10 Tf 0 g".to_vec()));
        let ap = synthesise_with_fonts(&d, &direct, &|_| None).unwrap();
        assert_eq!(base_font_of(&ap), "Helvetica");
        let reported: Vec<String> = crate::extractors::warnings::drain_global_warnings()
            .into_iter()
            .map(|w| w.message)
            .collect();
        assert!(
            reported
                .iter()
                .any(|m| m.contains("Fancy") && m.contains("Helvetica")),
            "{reported:?}"
        );
    }

    /// A tab is shown, and measured, as a space: right-aligned text with a
    /// tab ends at the margin as the same text with a space does.
    #[test]
    fn test_a_tab_in_a_note_is_a_space() {
        let mut tabbed = free_text(utf16("a\tb"));
        tabbed.insert("Q".to_string(), Object::Integer(2));
        let mut spaced = free_text(utf16("a b"));
        spaced.insert("Q".to_string(), Object::Integer(2));
        assert_eq!(content(&tabbed), content(&spaced));
    }

    /// A line of a script written without spaces breaks between characters
    /// at the box width.
    #[test]
    fn test_wrap_breaks_a_word_wider_than_the_line_between_characters() {
        let lines = wrap_helvetica("aaaaaaaaaaaaaaaaaaaa", 10.0, 30.0, 100);
        assert!(lines.len() > 1, "{lines:?}");
        assert!(lines.iter().all(|(_, w)| *w <= 30.0 + 1e-3), "{lines:?}");
        let joined: String = lines.iter().map(|(l, _)| l.as_str()).collect();
        assert_eq!(joined, "aaaaaaaaaaaaaaaaaaaa");
    }

    /// Delimiters inside a string stay escaped alongside the octal codes.
    #[test]
    fn test_escape_writes_codes_and_escapes_delimiters() {
        assert_eq!(escape("(a)\\\u{e9}\u{20ac}"), "\\(a\\)\\\\\\351\\200");
        assert_eq!(escape("\u{3a9}"), "");
    }

    fn pdf_string(s: &str) -> Object {
        Object::String(s.as_bytes().to_vec())
    }

    fn widget(entries: &[(&str, Object)]) -> HashMap<String, Object> {
        let mut d = dict(&[
            ("Subtype", Object::Name("Widget".into())),
            ("Rect", reals(&[0.0, 0.0, 100.0, 20.0])),
        ]);
        d.extend(dict(entries));
        d
    }

    fn widget_content(d: &HashMap<String, Object>, form: FormEntry<'_>) -> Option<String> {
        synthesise_in_form(d, &direct, &|_| None, form)
            .map(|ap| String::from_utf8(ap.content).unwrap())
    }

    #[test]
    fn test_combo_box_shows_the_display_text_of_its_value() {
        let d = widget(&[
            ("FT", Object::Name("Ch".into())),
            ("Ff", Object::Integer(1 << 17)),
            ("V", pdf_string("b")),
            (
                "Opt",
                Object::Array(vec![
                    Object::Array(vec![pdf_string("a"), pdf_string("First")]),
                    Object::Array(vec![pdf_string("b"), pdf_string("Second")]),
                ]),
            ),
        ]);
        let content = widget_content(&d, &|_| None).expect("an appearance");
        assert!(content.contains("(Second) Tj"), "{content}");
    }

    #[test]
    fn test_list_box_highlights_the_options_its_indices_select() {
        let d = widget(&[
            ("FT", Object::Name("Ch".into())),
            ("Opt", Object::Array(vec![pdf_string("One"), pdf_string("Two")])),
            ("I", Object::Array(vec![Object::Integer(1)])),
            ("DA", pdf_string("/Helv 8 Tf 0 g")),
        ]);
        let content = widget_content(&d, &|_| None).expect("an appearance");
        assert_eq!(content.matches(" re f").count(), 1, "one highlight: {content}");
        assert!(content.contains("(One) Tj") && content.contains("(Two) Tj"), "{content}");
    }

    #[test]
    fn test_field_takes_the_forms_da_and_q_when_it_has_none() {
        let d = widget(&[("FT", Object::Name("Tx".into())), ("V", pdf_string("x"))]);
        let form = |key: &str| match key {
            "DA" => Some(pdf_string("/Helv 9 Tf 1 0 0 rg")),
            "Q" => Some(Object::Integer(2)),
            _ => None,
        };
        let content = widget_content(&d, &form).expect("an appearance");
        assert!(content.contains("/F0 9 Tf 1 0 0 rg"), "{content}");
        let field_own = widget(&[
            ("FT", Object::Name("Tx".into())),
            ("V", pdf_string("x")),
            ("DA", pdf_string("/Helv 7 Tf 0 g")),
        ]);
        let content = widget_content(&field_own, &form).expect("an appearance");
        assert!(content.contains("/F0 7 Tf 0 g"), "the field's own /DA wins: {content}");
    }

    #[test]
    fn test_widget_background_and_border_come_from_its_appearance_characteristics() {
        let d = widget(&[
            ("FT", Object::Name("Tx".into())),
            ("V", pdf_string("x")),
            ("DA", pdf_string("/Helv 9 Tf 0 g")),
            (
                "MK",
                Object::Dictionary(dict(&[("BG", reals(&[1.0])), ("BC", reals(&[0.0, 0.0, 1.0]))])),
            ),
        ]);
        let content = widget_content(&d, &|_| None).expect("an appearance");
        assert!(content.contains("1 g\n0 0 100 20 re f"), "{content}");
        assert!(content.contains("0 0 1 RG"), "{content}");
    }

    #[test]
    fn test_a_field_without_a_value_shows_only_its_box() {
        let boxed = widget(&[
            ("FT", Object::Name("Tx".into())),
            ("MK", Object::Dictionary(dict(&[("BC", reals(&[0.0]))]))),
        ]);
        let content = widget_content(&boxed, &|_| None).expect("the box");
        assert!(content.contains(" re S") && !content.contains("BT"), "{content}");
        let bare = widget(&[("FT", Object::Name("Tx".into()))]);
        assert!(widget_content(&bare, &|_| None).is_none());
    }

    #[test]
    fn test_a_variable_text_widget_is_a_text_or_choice_field() {
        let tx = widget(&[("FT", Object::Name("Tx".into()))]);
        let btn = widget(&[("FT", Object::Name("Btn".into()))]);
        assert!(is_variable_text_widget(&tx, &direct));
        assert!(!is_variable_text_widget(&btn, &direct));
        assert!(!has_text_to_show(&tx, &direct));
    }
}
