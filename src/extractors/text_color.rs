//! The colour a text span reports, for a colour set in any colour space.
//!
//! ISO 32000-1:2008 §8.6.3 and §8.6.8: `cs`/`CS` name either a device space or
//! a resource in the current `/ColorSpace` dictionary (§7.8.3), and `sc`/`scn`
//! give components in that space. A span's colour is reported in sRGB through
//! the colour-space engine the renderer paints with ([`crate::color::space`]):
//! a tint through the Separation or DeviceN tint transform into the alternate
//! space (§8.6.6.4, §8.6.6.5), an index through the Indexed palette into the
//! base space (§8.6.6.3), Lab and the calibrated spaces through CIE XYZ
//! (§8.6.5), an ICCBased space through its embedded profile, or its
//! `/Alternate` when no CMM can use the profile (§8.6.5.5), a device space
//! named inside another through the page's Default* space (§8.6.5.6), and
//! CMYK through the document's output intent. So the colour reported for a
//! span is the colour it is painted in. A Pattern space, and the `/None`
//! colorant, have no colour of their own to report.
//!
//! A space is resolved once per name into a [`ColorSpacePlan`], which keeps
//! the caches its colours share: a tint transform prepared (a sampled
//! function's stream decoded, a calculator program compiled), an embedded
//! profile parsed and its transform built. Each `sc`/`scn` then only
//! converts, so a stream of colour operators costs no decoding per operator.

use crate::color::space::{IccTransformCache, ResolutionContext, SpaceColor, TintProgramCache};
use crate::document::PdfDocument;
use crate::object::Object;

/// A colour converted for reporting: sRGB, and the CMYK it was given as when
/// it was given as CMYK.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ReportedColor {
    pub rgb: (f32, f32, f32),
    pub cmyk: Option<(f32, f32, f32, f32)>,
}

/// A colour space resolved for converting components to a reported colour.
pub(crate) enum ColorSpacePlan {
    /// A space whose colours the shared engine resolves.
    Space(Box<SpacePlan>),
    /// A space with no colour to report: Pattern, or only `/None` colorants.
    NoColour,
}

/// A colour space and what its colours share.
pub(crate) struct SpacePlan {
    /// The space, its reference (if it was one) resolved.
    space: Object,
    /// How many components a colour in it has, when that can be told.
    components: Option<usize>,
    /// The page's `/DefaultGray`, `/DefaultRGB` and `/DefaultCMYK` spaces
    /// (§8.6.5.6), for a device family named inside this one.
    defaults: [Option<Object>; 3],
    /// The document's CMYK output intent profile (§14.11.5), read the first
    /// time a colour in this space needs it.
    output_intent: std::sync::OnceLock<Option<std::sync::Arc<crate::color::IccProfile>>>,
    /// The document's shared caches; see [`TextColourCaches`].
    caches: std::sync::Arc<TextColourCaches>,
    /// The space's initial colour, converted on first need: every `cs`
    /// that sets the space sets this colour (§8.6.8), and a stream may set
    /// one space many times.
    initial: std::sync::OnceLock<Option<ReportedColor>>,
}

/// The compiled ICC transforms and tint programs of one document's text
/// colours, shared by every [`ColorSpacePlan`] built for it.
#[derive(Default)]
pub(crate) struct TextColourCaches {
    icc: IccTransformCache,
    functions: TintProgramCache,
}

impl TextColourCaches {
    /// The compiled transform of `profile`, built once for the document.
    pub(crate) fn transform_of(
        &self,
        profile: &std::sync::Arc<crate::color::IccProfile>,
        intent: crate::color::RenderingIntent,
    ) -> std::sync::Arc<crate::color::Transform> {
        self.icc.get_or_build(profile, intent)
    }
}

#[cfg(any(test, feature = "test-support"))]
impl TextColourCaches {
    /// How many ICC transforms the document's text colours have built.
    pub(crate) fn icc_build_count(&self) -> usize {
        self.icc.build_count()
    }

    /// How many CMYK colours the profiles of the document's text colours
    /// have been evaluated at; `None` when the CMM does not tell.
    pub(crate) fn icc_cmyk_profile_evaluations(&self) -> Option<usize> {
        self.icc.cmyk_profile_evaluations()
    }

    /// How many times the document's text colours asked for an ICC
    /// transform, built or found.
    pub(crate) fn icc_lookup_count(&self) -> usize {
        self.icc.lookup_count()
    }
}

impl std::fmt::Debug for ColorSpacePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Space(plan) => write!(f, "Space({:?})", plan.space),
            Self::NoColour => f.write_str("NoColour"),
        }
    }
}

/// A document with no objects, to resolve a space in for a caller that has
/// none (a content stream read without its file): the space's own direct
/// entries are read, and a reference inside it resolves to nothing.
fn no_document() -> &'static PdfDocument {
    static DOC: std::sync::OnceLock<PdfDocument> = std::sync::OnceLock::new();
    DOC.get_or_init(|| {
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let catalog = pdf.len();
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        let pages = pdf.len();
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!(
                "xref\n0 3\n0000000000 65535 f \n{catalog:010} 00000 n \n{pages:010} 00000 n \n\
                 trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
            )
            .as_bytes(),
        );
        PdfDocument::from_bytes(pdf).expect("an empty document parses")
    })
}

fn resolve(doc: &PdfDocument, obj: &Object) -> Object {
    match obj.as_reference() {
        Some(r) => doc.load_object(r).unwrap_or_else(|_| obj.clone()),
        None => obj.clone(),
    }
}

impl ColorSpacePlan {
    /// Resolve `space`, a colour space object, into a plan, with no Default*
    /// spaces in force. `None` when `space` is not a name or an array; the
    /// caller keeps its fallback.
    pub(crate) fn build(doc: Option<&PdfDocument>, space: &Object) -> Option<Self> {
        Self::build_in(doc, space, Default::default())
    }

    /// [`Self::build`] with the page's `/DefaultGray`, `/DefaultRGB` and
    /// `/DefaultCMYK` colour spaces, each resolved, in force (§8.6.5.6).
    pub(crate) fn build_in(
        doc: Option<&PdfDocument>,
        space: &Object,
        defaults: [Option<Object>; 3],
    ) -> Option<Self> {
        let doc: &PdfDocument = match doc {
            Some(d) => d,
            None => no_document(),
        };
        let space = resolve(doc, space);
        let (family, names) = match &space {
            Object::Name(n) => (n.as_str(), None),
            Object::Array(a) => (a.first()?.as_name()?, a.get(1)),
            _ => return None,
        };
        // A pattern paints by its own machinery; the colorant /None — every
        // colorant /None, for DeviceN — paints nothing (§8.6.6.4, §8.6.6.5).
        let discards = matches!(family, "Separation" | "DeviceN")
            && names.is_some_and(|n| {
                crate::color::space::colorant_names_are_all_none(&resolve(doc, n))
            });
        if family == "Pattern" || discards {
            return Some(Self::NoColour);
        }
        let spaces = std::collections::HashMap::new();
        let components =
            crate::color::space::initial_components(&space, &ResolutionContext::new(doc, &spaces))
                .map(|c| c.len());
        Some(Self::Space(Box::new(SpacePlan {
            space,
            components,
            defaults,
            output_intent: std::sync::OnceLock::new(),
            caches: doc.text_colour_caches(),
            initial: std::sync::OnceLock::new(),
        })))
    }

    /// The colour `c` gives in this space; `None` when it has no colour, when
    /// `c` has fewer components than the space takes, and when the engine
    /// could only approximate it (a profile, palette or tint transform it
    /// cannot read) — the reported colour is never a guess.
    pub(crate) fn convert(&self, doc: Option<&PdfDocument>, c: &[f32]) -> Option<ReportedColor> {
        self.convert_of(doc, c, None)
    }

    /// [`Self::convert`] for a reader who does not read the value when
    /// `unread` is given: a colour that needs a colour transform built and
    /// can report nothing comes back as black, and `unread` is raised. A
    /// colour that could fail or report still goes the whole way, so what is
    /// said about it and whether it is `None` do not change.
    pub(crate) fn convert_of(
        &self,
        doc: Option<&PdfDocument>,
        c: &[f32],
        unread: Option<&std::cell::Cell<bool>>,
    ) -> Option<ReportedColor> {
        let Self::Space(plan) = self else {
            return None;
        };
        if plan.components.is_some_and(|n| c.len() < n) {
            return None;
        }
        let doc: &PdfDocument = match doc {
            Some(d) => d,
            None => no_document(),
        };
        let spaces = std::collections::HashMap::new();
        let approximated = std::cell::Cell::new(false);
        let [gray, rgb, cmyk] = &plan.defaults;
        let ctx = ResolutionContext::new(doc, &spaces)
            .with_output_intent_on_demand(&plan.output_intent)
            .with_defaults(gray.as_ref(), rgb.as_ref(), cmyk.as_ref())
            .with_icc_transform_cache(Some(&plan.caches.icc))
            .with_tint_program_cache(Some(&plan.caches.functions))
            .with_approximation_flag(&approximated)
            .with_colour_values_unread(unread);
        let color = crate::color::space::resolve_space(&plan.space, c, &ctx);
        if approximated.get() {
            return None;
        }
        let rgb = crate::color::space::space_color_rgb(color, &ctx)?;
        let rgb = (rgb.0.clamp(0.0, 1.0), rgb.1.clamp(0.0, 1.0), rgb.2.clamp(0.0, 1.0));
        let cmyk = match color {
            SpaceColor::Cmyk { c, m, y, k } | SpaceColor::IccCmyk { c, m, y, k, .. } => {
                Some((c, m, y, k))
            },
            SpaceColor::Rgb { .. } | SpaceColor::Discard => None,
        };
        Some(ReportedColor { rgb, cmyk })
    }

    /// The initial colour of this space (§8.6.8, Table 74's `cs` row): black
    /// in a device or calibrated space, the full tint of every colorant in a
    /// Separation or DeviceN space, index 0 in an Indexed space, and the
    /// value nearest 0.0 inside a Lab or ICCBased space's ranges. Converted
    /// once for the plan, however often the space is set: a plan is built
    /// for one document, and its colours depend on nothing else.
    pub(crate) fn initial(&self, doc: Option<&PdfDocument>) -> Option<ReportedColor> {
        self.initial_of(doc, None)
    }

    /// [`Self::initial`] for a reader who does not read the value when
    /// `unread` is given (see [`Self::convert_of`]). A value left unworked out
    /// is not kept as the plan's initial colour.
    pub(crate) fn initial_of(
        &self,
        doc: Option<&PdfDocument>,
        unread: Option<&std::cell::Cell<bool>>,
    ) -> Option<ReportedColor> {
        let Self::Space(plan) = self else {
            return None;
        };
        if let (Some(_), None) = (unread, plan.initial.get()) {
            let spaces = std::collections::HashMap::new();
            let resolver: &PdfDocument = match doc {
                Some(d) => d,
                None => no_document(),
            };
            let ctx = ResolutionContext::new(resolver, &spaces);
            let comps = crate::color::space::initial_components(&plan.space, &ctx)?;
            let initial = self.convert_of(doc, &comps, unread);
            if unread.is_none_or(|flag| !flag.get()) {
                let _ = plan.initial.set(initial);
            }
            return initial;
        }
        *plan.initial.get_or_init(|| {
            let spaces = std::collections::HashMap::new();
            let resolver: &PdfDocument = match doc {
                Some(d) => d,
                None => no_document(),
            };
            let ctx = ResolutionContext::new(resolver, &spaces);
            let comps = crate::color::space::initial_components(&plan.space, &ctx)?;
            self.convert(doc, &comps)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty document to resolve spaces in.
    fn doc() -> PdfDocument {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [] /Count 0 >>",
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(b"xref\n0 3\n0000000000 65535 f \n");
        for off in &offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
        );
        PdfDocument::from_bytes(pdf).unwrap()
    }

    fn name(n: &str) -> Object {
        Object::Name(n.to_string())
    }

    fn rgb(c: Option<ReportedColor>) -> (f32, f32, f32) {
        c.expect("a colour").rgb
    }

    fn plan(doc: &PdfDocument, space: &Object) -> ColorSpacePlan {
        ColorSpacePlan::build(Some(doc), space).expect("a plan")
    }

    /// Every plan built for one document compiles into the document's one
    /// set of caches, so a profile shared by many pages, passes and threads
    /// is compiled once; another document's plans have their own.
    #[test]
    fn test_every_colour_plan_of_a_document_shares_the_documents_caches() {
        let caches = |p: &ColorSpacePlan| match p {
            ColorSpacePlan::Space(plan) => std::sync::Arc::clone(&plan.caches),
            ColorSpacePlan::NoColour => panic!("a space"),
        };
        let one = doc();
        let other = doc();
        let rgb = plan(&one, &name("DeviceRGB"));
        let cmyk = plan(&one, &name("DeviceCMYK"));
        let elsewhere = plan(&other, &name("DeviceRGB"));
        assert!(std::sync::Arc::ptr_eq(&caches(&rgb), &caches(&cmyk)));
        assert!(!std::sync::Arc::ptr_eq(&caches(&rgb), &caches(&elsewhere)));
    }

    /// The initial colour a plan keeps is the colour its initial components
    /// convert to (§8.6.8: black, `0 0 0 1`, for DeviceCMYK), the same at
    /// every asking.
    #[test]
    fn test_the_initial_colour_kept_is_the_converted_initial_components() {
        let doc = doc();
        let cmyk = plan(&doc, &name("DeviceCMYK"));
        let expected = cmyk.convert(Some(&doc), &[0.0, 0.0, 0.0, 1.0]);
        assert!(expected.is_some());
        assert_eq!(cmyk.initial(Some(&doc)), expected);
        assert_eq!(cmyk.initial(Some(&doc)), expected);
    }

    #[test]
    fn test_a_lab_space_starts_at_the_value_nearest_zero_inside_its_range() {
        let doc = doc();
        let lab = |range: &str| {
            let mut d = std::collections::HashMap::new();
            d.insert(
                "WhitePoint".to_string(),
                Object::Array(vec![Object::Real(0.9505), Object::Real(1.0), Object::Real(1.089)]),
            );
            let nums: Vec<Object> = range
                .split(' ')
                .map(|n| Object::Real(n.parse().unwrap()))
                .collect();
            d.insert("Range".to_string(), Object::Array(nums));
            plan(&doc, &Object::Array(vec![name("Lab"), Object::Dictionary(d)]))
        };
        let d = Some(&doc);
        let narrow = lab("10 100 -100 100");
        assert_eq!(narrow.initial(d), narrow.convert(d, &[0.0, 10.0, 0.0]));
        let below = lab("-100 -20 -100 100");
        assert_eq!(below.initial(d), below.convert(d, &[0.0, -20.0, 0.0]));
        let wide = lab("-100 100 -100 100");
        assert_eq!(wide.initial(d), wide.convert(d, &[0.0, 0.0, 0.0]));
    }

    #[test]
    fn test_device_spaces_and_their_abbreviations() {
        let doc = doc();
        let d = Some(&doc);
        assert_eq!(rgb(plan(&doc, &name("DeviceGray")).convert(d, &[0.25])), (0.25, 0.25, 0.25));
        assert_eq!(rgb(plan(&doc, &name("G")).convert(d, &[0.25])), (0.25, 0.25, 0.25));
        assert_eq!(rgb(plan(&doc, &name("RGB")).convert(d, &[1.0, 0.0, 0.5])), (1.0, 0.0, 0.5));
        let cmyk = plan(&doc, &name("DeviceCMYK"))
            .convert(d, &[0.0, 0.0, 0.0, 1.0])
            .unwrap();
        assert_eq!(cmyk.cmyk, Some((0.0, 0.0, 0.0, 1.0)));
    }

    #[test]
    fn test_indexed_clamps_the_index_into_its_table() {
        let doc = doc();
        let d = Some(&doc);
        let space = Object::Array(vec![
            name("Indexed"),
            name("DeviceRGB"),
            Object::Integer(1),
            Object::String(vec![255, 0, 0, 0, 0, 255]),
        ]);
        let p = plan(&doc, &space);
        assert_eq!(rgb(p.convert(d, &[0.0])), (1.0, 0.0, 0.0));
        assert_eq!(rgb(p.convert(d, &[7.0])), (0.0, 0.0, 1.0));
        assert_eq!(rgb(p.initial(d)), (1.0, 0.0, 0.0));
    }

    #[test]
    fn test_pattern_and_the_none_colorant_have_no_colour() {
        let doc = doc();
        let d = Some(&doc);
        assert!(plan(&doc, &name("Pattern")).convert(d, &[1.0]).is_none());
        let none = Object::Array(vec![
            name("Separation"),
            name("None"),
            name("DeviceGray"),
            Object::Null,
        ]);
        assert!(plan(&doc, &none).convert(d, &[1.0]).is_none());
        let all_none = Object::Array(vec![
            name("DeviceN"),
            Object::Array(vec![name("None"), name("None")]),
            name("DeviceGray"),
            Object::Null,
        ]);
        assert!(matches!(plan(&doc, &all_none), ColorSpacePlan::NoColour));
    }

    /// A space nested past the engine's bound — one that names itself, in
    /// effect — is not resolved without end, and gives no reported colour:
    /// the engine could only approximate it.
    #[test]
    fn test_a_space_nested_past_the_bound_has_no_reported_colour() {
        let doc = doc();
        let mut space = name("DeviceGray");
        for _ in 0..20 {
            space = Object::Array(vec![
                name("Indexed"),
                space,
                Object::Integer(0),
                Object::String(vec![0]),
            ]);
        }
        assert_eq!(plan(&doc, &space).convert(Some(&doc), &[0.0]), None);
        let shallow = Object::Array(vec![
            name("Indexed"),
            name("DeviceGray"),
            Object::Integer(0),
            Object::String(vec![0]),
        ]);
        assert_eq!(rgb(plan(&doc, &shallow).convert(Some(&doc), &[0.0])), (0.0, 0.0, 0.0));
    }

    /// A tint transform is evaluated once for each tint a page sets, however
    /// often it sets it, and each glyph still takes its own tint's colour.
    #[test]
    fn test_a_tint_transform_is_evaluated_once_for_each_tint() {
        let program = "{ 0 0 0 4 -1 roll }";
        let mut content = String::from("BT /F1 12 Tf 72 700 Td /CS0 cs ");
        for i in 0..200 {
            content.push_str(&format!("{} scn (x) Tj ", (i % 4) as f32 / 4.0));
        }
        content.push_str("ET");
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 4 0 R >> /ColorSpace << /CS0 [/Separation /Black \
             /DeviceCMYK 6 0 R] >> >> >>"
                .to_string(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            format!(
                "<< /FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1] /Length {} >>\nstream\n{program}\nendstream",
                program.len()
            ),
        ];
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
        let doc = crate::PdfDocument::from_bytes(pdf).unwrap();
        crate::color::space::reset_tint_evaluations();
        let chars = doc.extract_chars(0).unwrap();
        // The four tints, and the initial colour `cs` sets.
        assert_eq!(crate::color::space::tint_evaluations(), 5);
        let mut by_x: Vec<_> = chars.iter().collect();
        by_x.sort_by(|a, b| a.origin_x.total_cmp(&b.origin_x));
        assert!(by_x.len() > 8);
        for (i, c) in by_x.iter().enumerate() {
            assert_eq!(c.color, by_x[i % 4].color, "glyph {i}");
        }
        assert_ne!(by_x[0].color, by_x[2].color);
    }

    /// A page that sets the same Separation space many times and calls `scn`
    /// on every glyph compiles its tint transform once: the plan is resolved
    /// once per name and evaluated after.
    #[test]
    fn test_a_tint_transform_is_prepared_once_however_often_it_is_used() {
        let program = "{ 0 0 0 4 -1 roll }";
        let mut content = String::from("BT /F1 12 Tf 72 700 Td ");
        for i in 0..50 {
            content.push_str("/CS0 cs ");
            for _ in 0..20 {
                content.push_str(&format!("{} scn (x) Tj ", (i % 10) as f32 / 10.0));
            }
        }
        content.push_str("ET");
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R \
             /Resources << /Font << /F1 4 0 R >> /ColorSpace << /CS0 [/Separation /Black \
             /DeviceCMYK 6 0 R] >> >> >>"
                .to_string(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            format!(
                "<< /FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1] /Length {} >>\nstream\n{program}\nendstream",
                program.len()
            ),
        ];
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
        let doc = crate::PdfDocument::from_bytes(pdf).unwrap();
        let before = crate::functions::compile_count();
        let chars = doc.extract_chars(0).unwrap();
        assert!(!chars.is_empty());
        assert_eq!(crate::functions::compile_count() - before, 1);
    }
}
