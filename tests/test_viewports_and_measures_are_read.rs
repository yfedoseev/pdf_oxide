//! A page's viewports and their measure dictionaries are readable.
//!
//! ISO 32000-1 §12.9: a page's `/VP` array holds viewports (Table 260),
//! each a region with an optional measure dictionary giving its scale and
//! units: rectilinear (Tables 261-263) or, in PDF 2.0 and Adobe Extension
//! Level 3 geospatial PDF, geospatial (`/Subtype /GEO`). An image or an
//! annotation may carry its own `/Measure`. None of this was read.

use pdf_oxide::measure::Measure;
use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
         /VP [<< /Type /Viewport /BBox [0 0 100 100] /Name (Floor plan) \
              /Measure << /Type /Measure /Subtype /RL /R (1 in = 10 ft) \
                /X [<< /U (ft) /C 0.1389 >>] \
                /D [<< /U (ft) /C 0.1389 >> << /U (in) /C 12 /F /F /D 8 >>] \
                /A [<< /U (sq ft) /C 0.0193 >>] /O [10 20] >> >> \
              << /BBox [100 100 300 300] /Measure 4 0 R >>] \
         /Resources << /XObject << /Im0 5 0 R >> >> >>"
            .to_string(),
        "<< /Type /Measure /Subtype /GEO /GCS << /Type /GEOGCS /EPSG 4326 \
         /WKT (GEOGCS[\"WGS 84\"]) >> /PDU [/KM /SQKM /DEG] \
         /GPTS [40 -74 40 -73 41 -73 41 -74] /LPTS [0 0 1 0 1 1 0 1] >>"
            .to_string(),
        "<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray \
         /BitsPerComponent 8 /Measure 4 0 R /Length 1 >>\nstream\n\u{0}\nendstream"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

#[test]
fn test_rectilinear_and_geospatial_viewports_are_read() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let viewports = doc.page_viewports(0).unwrap();
    assert_eq!(viewports.len(), 2);

    assert_eq!(viewports[0].bbox, [0.0, 0.0, 100.0, 100.0]);
    assert_eq!(viewports[0].name.as_deref(), Some("Floor plan"));
    let Some(Measure::Rectilinear(rl)) = &viewports[0].measure else {
        panic!("not rectilinear: {:?}", viewports[0].measure);
    };
    assert_eq!(rl.scale_ratio, "1 in = 10 ft");
    assert_eq!(rl.origin, Some([10.0, 20.0]));
    assert_eq!(rl.distance.len(), 2);
    assert_eq!(rl.distance[1].unit, "in");
    assert_eq!(rl.distance[1].conversion, 12.0);
    assert_eq!((rl.distance[1].fraction.as_str(), rl.distance[1].precision), ("F", 8));
    // Table 263's defaults.
    let ft = &rl.x[0];
    assert_eq!((ft.fraction.as_str(), ft.precision), ("D", 100));
    assert_eq!((ft.thousands.as_str(), ft.decimal.as_str()), (",", "."));
    assert_eq!(ft.label_position, "S");

    let Some(Measure::Geospatial(geo)) = &viewports[1].measure else {
        panic!("not geospatial: {:?}", viewports[1].measure);
    };
    let gcs = geo.gcs.as_ref().expect("no /GCS");
    assert_eq!((gcs.kind.as_str(), gcs.epsg), ("GEOGCS", Some(4326)));
    assert_eq!(gcs.wkt.as_deref(), Some("GEOGCS[\"WGS 84\"]"));
    assert_eq!(geo.display_units, vec!["KM", "SQKM", "DEG"]);
    assert_eq!(geo.geo_points, vec![40.0, -74.0, 40.0, -73.0, 41.0, -73.0, 41.0, -74.0]);
    assert_eq!(geo.local_points.len(), 8);
    assert_eq!(geo.bounds, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]);

    // An image's own /Measure.
    let image = doc.measure_of(ObjectRef::new(5, 0)).unwrap();
    assert!(matches!(image, Some(Measure::Geospatial(_))), "{image:?}");
    // **The control.** An object without /Measure has none.
    assert_eq!(doc.measure_of(ObjectRef::new(3, 0)).unwrap(), None);
}
