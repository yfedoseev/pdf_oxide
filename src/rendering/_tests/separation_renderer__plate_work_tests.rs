use super::*;

/// A page with `inks` Separation inks and `paints` small fills, each in
/// the next ink in turn, none overlapping; with `flood`, each ink first
/// fills the whole page, so every later knockout lands on ink.
fn many_inks(inks: usize, paints: usize, flood: bool) -> PdfDocument {
    let mut spaces = String::new();
    for k in 0..inks {
        spaces.push_str(&format!(
            "/CS{k} [/Separation /Ink{k} /DeviceGray << /FunctionType 2 /Domain [0 1] \
                 /C0 [1] /C1 [0] /N 1 >>] "
        ));
    }
    // Paints sit 30 pt apart, wider than a 4 pt box and its margins at
    // the 18 dpi the tests render at.
    let spacing = if paints <= 256 { 30 } else { 10 };
    let mut content = String::new();
    if flood {
        for k in 0..inks {
            content.push_str(&format!("/CS{k} cs 0.5 scn 0 0 500 500 re f\n"));
        }
    }
    for p in 0..paints {
        let per_row = 500 / spacing;
        let (x, y) = ((p % per_row) * spacing, (p / per_row) * spacing);
        content.push_str(&format!("/CS{} cs 1 scn {x} {y} 4 4 re f\n", p % inks));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 500] /Contents 4 0 R \
                 /Resources << /ColorSpace << {spaces}>> >> >>"
        ),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    PdfDocument::from_bytes(pdf).unwrap()
}

fn visits_and_reports(doc: &PdfDocument) -> (usize, usize, Vec<SeparationPlate>) {
    crate::work::reset();
    let plates = render_separations(doc, 0, 18).expect("separations");
    let visits = crate::work::count(crate::work::Work::SeparationPlateVisits);
    let reports = doc
        .take_structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("knockouts"))
        .count();
    (visits, reports, plates)
}

#[test]
fn test_knockouts_over_bare_plate_cost_nothing_however_many_plates_there_are() {
    // 200 spot plates (under the plate limit, which the process plates
    // share), each inked once by a paint far from the others: every
    // knockout lands on bare plate, so only the paints themselves are drawn.
    let paints = 200;
    let (visits, reports, plates) = visits_and_reports(&many_inks(200, paints, false));
    assert_eq!(visits, paints, "only the inking paints are drawn");
    assert_eq!(reports, 0, "nothing is left undrawn");
    assert!(
        plates
            .iter()
            .filter(|p| p.data.iter().any(|&v| v > 0))
            .count()
            >= 150,
        "the inks are drawn on their plates"
    );
}

#[test]
fn test_knockouts_over_ink_past_the_budget_are_reported_and_the_work_stays_linear() {
    // 256 plates each inked page-wide, then 2,000 paints: every paint
    // would erase 255 inked plates.
    let paints = 2000;
    let all_paints = paints + 256;
    let (visits, reports, _) = visits_and_reports(&many_inks(256, paints, true));
    let bound =
        (KNOCKOUT_ALLOWANCE + KNOCKOUTS_PER_PAINT * all_paints as u64) as usize + all_paints;
    assert!(visits <= bound, "{visits} plate visits for {all_paints} paints (bound {bound})");
    assert_eq!(reports, 1, "the knockouts left undrawn are reported once");
}

#[test]
fn test_a_page_of_a_few_overlapping_inks_draws_every_knockout() {
    let paints = 2000;
    let (visits, reports, plates) = visits_and_reports(&many_inks(8, paints, true));
    assert!(plates.len() >= 8, "a plate per ink: {}", plates.len());
    assert_eq!(reports, 0, "nothing is left undrawn");
    // Every paint inks one plate and erases each other plate that has
    // ink (all of them after the floods).
    assert!(
        visits >= (8 + paints) * 8 - 64,
        "{visits} visits: a knockout over ink was skipped"
    );
}

/// A space is asked for its inks once, however often it is named, and has no more than
/// Annex C lets it have.
#[test]
fn test_the_inks_of_a_space_are_those_annex_c_allows() {
    let names: String = (0..40).map(|i| format!("/Ink{i} ")).collect();
    let content = "/Many cs 0.5 scn 0 0 9 9 re f ".repeat(3);
    let pdf = format!(
        "%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
         2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n\
         3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R /Resources \
         << /ColorSpace << /Many [/DeviceN [{names}] /DeviceGray 5 0 R] >> >> >>\nendobj\n\
         4 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n\
         5 0 obj\n<< /FunctionType 2 /Domain [0 1] /N 1 >>\nendobj\n\
         trailer\n<< /Root 1 0 R >>\n%%EOF\n",
        content.len()
    );
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).expect("open");
    let found = InksFound::default();
    let mut inks: Vec<String> = collect_referenced_inks(&doc, 0, &found)
        .expect("inks")
        .into_iter()
        .collect();
    inks.sort();
    let mut expected: Vec<String> = (0..32).map(|i| format!("Ink{i}")).collect();
    expected.sort();
    assert_eq!(inks, expected);
}
