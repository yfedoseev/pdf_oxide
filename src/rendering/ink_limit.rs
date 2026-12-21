//! Total area coverage (TAC) of separation plates, and a limit on it.
//!
//! A press profile caps the sum of the process inks laid down at one point
//! (typically 300 to 330 per cent): beyond it the ink does not dry or sets off
//! on the sheet behind. [`total_area_coverage`] measures the sum on every pixel
//! of a page's plates, [`tac_report`] summarises it against a limit, and
//! [`limit_total_area_coverage`] brings the plates within a limit without
//! touching black or the spot inks.
//!
//! The plates are those of [`render_separations`](super::render_separations):
//! a pixel value is the ink's coverage, 255 being 100 per cent.

use crate::error::{Error, Result};

use super::SeparationPlate;

/// The process inks whose sum is the total area coverage, in the order the
/// limiter treats them: the three chromatic inks are reduced together, the
/// black is kept.
const PROCESS_INKS: [&str; 4] = ["Cyan", "Magenta", "Yellow", "Black"];

/// The total area coverage of a page, pixel by pixel.
#[derive(Debug, Clone, PartialEq)]
pub struct TacMap {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Row-major coverage in per cent, `0.0` to `400.0` for the four process
    /// inks (more with spot inks counted).
    pub percent: Vec<f32>,
}

/// How a page's total area coverage compares with a limit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TacReport {
    /// The limit measured against, in per cent.
    pub limit_percent: f32,
    /// The highest coverage found, in per cent.
    pub max_percent: f32,
    /// Pixels over the limit.
    pub pixels_over: u64,
    /// Pixels in the page.
    pub pixels: u64,
}

impl TacReport {
    /// Whether any pixel is over the limit.
    pub fn exceeds_limit(&self) -> bool {
        self.pixels_over > 0
    }
}

fn is_process(ink: &str) -> bool {
    PROCESS_INKS.contains(&ink)
}

/// The plates' common size, or an error when they differ or hold the wrong
/// number of samples.
fn common_size(plates: &[SeparationPlate]) -> Result<(u32, u32)> {
    let Some(first) = plates.first() else {
        return Ok((0, 0));
    };
    for plate in plates {
        let samples = (plate.width as usize)
            .checked_mul(plate.height as usize)
            .ok_or_else(|| Error::InvalidOperation("plate size overflows".into()))?;
        if plate.width != first.width || plate.height != first.height || plate.data.len() != samples
        {
            return Err(Error::InvalidOperation(format!(
                "plate {:?} is {}x{} with {} samples; the plates of a page share one size",
                plate.ink_name,
                plate.width,
                plate.height,
                plate.data.len()
            )));
        }
    }
    Ok((first.width, first.height))
}

/// The total area coverage of `plates`: the sum of the coverage of Cyan,
/// Magenta, Yellow and Black on each pixel, plus every other plate when
/// `include_spots` is true. A process ink without a plate is absent, that is
/// 0 per cent.
///
/// Fails when the plates are not all the same size.
pub fn total_area_coverage(plates: &[SeparationPlate], include_spots: bool) -> Result<TacMap> {
    let (width, height) = common_size(plates)?;
    let mut sum = vec![0u32; width as usize * height as usize];
    for plate in plates {
        if !is_process(&plate.ink_name) && !include_spots {
            continue;
        }
        for (s, &v) in sum.iter_mut().zip(&plate.data) {
            *s += u32::from(v);
        }
    }
    Ok(TacMap {
        width,
        height,
        percent: sum.into_iter().map(|s| s as f32 * 100.0 / 255.0).collect(),
    })
}

/// How `plates` stand against `limit_percent`: the highest coverage and the
/// number of pixels over it.
///
/// Fails as [`total_area_coverage`] does, and for a limit that is not a
/// positive number.
pub fn tac_report(
    plates: &[SeparationPlate],
    limit_percent: f32,
    include_spots: bool,
) -> Result<TacReport> {
    if !(limit_percent.is_finite() && limit_percent > 0.0) {
        return Err(Error::InvalidOperation(format!(
            "a total area coverage limit is a positive number of per cent, not {limit_percent}"
        )));
    }
    let (width, height) = common_size(plates)?;
    let counted: Vec<&SeparationPlate> = plates
        .iter()
        .filter(|p| include_spots || is_process(&p.ink_name))
        .collect();
    // Row by row, so no plane of the page's size is held to find a maximum
    // and a count. A sample is a whole step of 100/255 per cent; a limit that
    // falls between two steps is crossed at the next one up.
    let (mut max_sum, mut pixels_over) = (0u32, 0u64);
    let mut row = vec![0u32; width as usize];
    let limit_sum = limit_percent * 255.0 / 100.0 + 1e-3;
    for y in 0..height as usize {
        row.iter_mut().for_each(|s| *s = 0);
        for plate in &counted {
            let line = &plate.data[y * width as usize..(y + 1) * width as usize];
            for (s, &v) in row.iter_mut().zip(line) {
                *s += u32::from(v);
            }
        }
        for &sum in &row {
            max_sum = max_sum.max(sum);
            if sum as f32 > limit_sum {
                pixels_over += 1;
            }
        }
    }
    let max_percent = max_sum as f32 * 100.0 / 255.0;
    Ok(TacReport {
        limit_percent,
        max_percent,
        pixels_over,
        pixels: u64::from(width) * u64::from(height),
    })
}

/// Bring the process plates within `limit_percent` of total area coverage.
///
/// On a pixel over the limit, Cyan, Magenta and Yellow are scaled down
/// together, in proportion, until the four inks sum to the limit; Black and
/// the spot inks are kept, as a separation made for a press keeps its black
/// (an under-colour removal that ISO 32000-1 §10.3.4 leaves to the producer,
/// not a re-separation). When Black alone is over the limit, it is reduced to
/// the limit and the chromatic inks are removed. A pixel at or under the limit
/// is not touched. Spot inks are not counted.
///
/// Fails, leaving the plates as they were, as [`total_area_coverage`] does and
/// for a limit that is not a positive number. The plates a page lacks are not
/// made: a page with no Black plate has no Black to keep.
pub fn limit_total_area_coverage(plates: &mut [SeparationPlate], limit_percent: f32) -> Result<()> {
    if !(limit_percent.is_finite() && limit_percent > 0.0) {
        return Err(Error::InvalidOperation(format!(
            "a total area coverage limit is a positive number of per cent, not {limit_percent}"
        )));
    }
    let (width, height) = common_size(plates)?;
    let samples = width as usize * height as usize;
    let index = |name: &str| plates.iter().position(|p| p.ink_name == name);
    let (c, m, y, k) = (index("Cyan"), index("Magenta"), index("Yellow"), index("Black"));
    let limit = (limit_percent.min(400.0) * 255.0 / 100.0).max(0.0);
    for i in 0..samples {
        let value = |plate: Option<usize>| plate.map_or(0.0, |p| f32::from(plates[p].data[i]));
        let (vc, vm, vy, vk) = (value(c), value(m), value(y), value(k));
        let total = vc + vm + vy + vk;
        if total <= limit + 1e-3 {
            continue;
        }
        let (nc, nm, ny, nk) = if vk >= limit {
            (0.0, 0.0, 0.0, limit)
        } else {
            let chromatic = vc + vm + vy;
            let scale = (limit - vk) / chromatic;
            (vc * scale, vm * scale, vy * scale, vk)
        };
        for (plate, new) in [(c, nc), (m, nm), (y, ny), (k, nk)] {
            if let Some(p) = plate {
                // Rounded down: rounding up could leave a pixel a step over.
                plates[p].data[i] = new.floor().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(())
}

/// Render the separation plates of a page and bring them within
/// `limit_percent` of total area coverage (the process inks only).
///
/// Returns the limited plates and the report on the plates as rendered,
/// before the limit was applied. When the page exceeds the limit, the
/// document gets a structured warning saying by how much and on how many
/// pixels: a page that was changed to fit the press is not silent about it.
pub fn render_separations_within_tac(
    doc: &crate::document::PdfDocument,
    page_num: usize,
    dpi: u32,
    limit_percent: f32,
) -> Result<(Vec<SeparationPlate>, TacReport)> {
    let mut plates = super::render_separations(doc, page_num, dpi)?;
    let report = tac_report(&plates, limit_percent, false)?;
    if report.exceeds_limit() {
        doc.push_structured_warning(crate::extractors::warnings::Warning {
            category: crate::extractors::warnings::WarningCategory::ContentChanged,
            page: Some(page_num),
            message: format!(
                "total area coverage reaches {:.0}% on {} of {} pixels, over the {:.0}% limit; \
                 cyan, magenta and yellow were reduced there",
                report.max_percent, report.pixels_over, report.pixels, report.limit_percent
            ),
            spec_section: None,
        });
        limit_total_area_coverage(&mut plates, limit_percent)?;
    }
    Ok((plates, report))
}

#[cfg(test)]
#[path = "_tests/ink_limit__tests.rs"]
mod tests;
