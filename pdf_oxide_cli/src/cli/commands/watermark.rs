use pdf_oxide::editor::SaveOptions;
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::WatermarkAnnotation;
use std::path::Path;

#[allow(clippy::too_many_arguments)]
pub fn run(
    file: &Path,
    text: &str,
    opacity: f32,
    rotation: f32,
    font_size: f32,
    color: Option<&str>,
    pages: Option<&str>,
    output: Option<&Path>,
    password: Option<&str>,
) -> pdf_oxide::Result<()> {
    let doc = super::open_doc(file, password)?;
    let page_count = doc.page_count()?;
    drop(doc);

    let page_indices = super::resolve_pages(pages, page_count)?;

    let color_rgb = color.map(|c| super::parse_rgb("--color", c)).transpose()?;

    let mut editor = super::open_editor(file, password)?;

    for &idx in &page_indices {
        let page_info = editor.get_page_info(idx)?;

        // Build watermark covering the full page
        let wm = match text.to_uppercase().as_str() {
            "CONFIDENTIAL" => WatermarkAnnotation::confidential(),
            "DRAFT" => WatermarkAnnotation::draft(),
            "SAMPLE" => WatermarkAnnotation::sample(),
            "DO NOT COPY" => WatermarkAnnotation::do_not_copy(),
            _ => WatermarkAnnotation::new(text),
        };

        let mut wm = wm
            .with_rect(Rect::new(0.0, 0.0, page_info.width, page_info.height))
            .with_opacity(opacity)
            .with_rotation(rotation)
            .with_font("Helvetica", font_size);

        if let Some([r, g, b]) = color_rgb {
            wm = wm.with_color(r, g, b);
        }

        editor.edit_page(idx, |page| {
            page.add_annotation(wm);
            Ok(())
        })?;
    }

    let out_path = output
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| super::output_beside(file, "_watermarked.pdf"));

    editor.save_with_options(
        &out_path,
        SaveOptions {
            compress: true,
            garbage_collect: true,
            ..Default::default()
        },
    )?;

    status!(
        "Added watermark '{}' to {} page(s) → {}",
        text,
        page_indices.len(),
        out_path.display()
    );

    Ok(())
}
