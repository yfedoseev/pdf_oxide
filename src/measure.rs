//! Measurement properties (ISO 32000-1 §12.9; PDF 2.0 §12.10 for
//! geospatial measure): the scale and units that apply to a page region, an
//! annotation or an image.
//!
//! Read-only: a page's `/VP` viewports (Table 260), each with an optional
//! measure dictionary that is rectilinear (Tables 261-263) or geospatial
//! (the `GEO` subtype of PDF 2.0 and Adobe Extension Level 3).

use crate::object::Object;
use std::collections::HashMap;

/// A page region with its own measurement scale (Table 260).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct Viewport {
    /// `/BBox`: the region, in default user space.
    pub bbox: [f64; 4],
    /// `/Name`: a title for the user interface.
    pub name: Option<String>,
    /// `/Measure`: the scale and units of measurements in the region.
    pub measure: Option<Measure>,
}

/// A measure dictionary (Table 261).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum Measure {
    /// `/Subtype /RL` (the default): a rectilinear coordinate system.
    Rectilinear(RectilinearMeasure),
    /// `/Subtype /GEO`: a geospatial coordinate system.
    Geospatial(GeospatialMeasure),
    /// A subtype this reader does not model, kept by name.
    Other(String),
}

/// A rectilinear measure dictionary (Table 262).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct RectilinearMeasure {
    /// `/R`: the scale ratio, such as `1in = 4ft`.
    pub scale_ratio: String,
    /// `/X`: the number format for changes along x (and y without `/Y`).
    pub x: Vec<NumberFormat>,
    /// `/Y`: the number format for changes along y.
    pub y: Vec<NumberFormat>,
    /// `/D`: the number format for distances.
    pub distance: Vec<NumberFormat>,
    /// `/A`: the number format for areas.
    pub area: Vec<NumberFormat>,
    /// `/T`: the number format for angles.
    pub angle: Vec<NumberFormat>,
    /// `/S`: the number format for slopes.
    pub slope: Vec<NumberFormat>,
    /// `/O`: the origin of the measurement coordinate system.
    pub origin: Option<[f64; 2]>,
    /// `/CYX`: the factor converting y units to x units.
    pub cyx: Option<f64>,
}

/// One element of a number format array (Table 263), with its defaults.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub struct NumberFormat {
    /// `/U`: the unit label.
    pub unit: String,
    /// `/C`: the conversion factor from the previous element's units.
    pub conversion: f64,
    /// `/F`: `D` decimal (the default), `F` fraction, `R` round, `T`
    /// truncate.
    pub fraction: String,
    /// `/D`: the precision or denominator (default 100).
    pub precision: i64,
    /// `/FD`: whether a fraction is shown unreduced (default false).
    pub no_reduce: bool,
    /// `/RT`: the thousands separator (default `,`).
    pub thousands: String,
    /// `/RD`: the decimal separator (default `.`).
    pub decimal: String,
    /// `/PS`: text before the label (default a space).
    pub prefix: String,
    /// `/SS`: text after the label (default a space).
    pub suffix: String,
    /// `/O`: the label is a suffix (`S`, the default) or prefix (`P`).
    pub label_position: String,
}

/// A geospatial measure dictionary (PDF 2.0 Table 266).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct GeospatialMeasure {
    /// `/Bounds`: the region of the unit square the measure covers, as x y
    /// pairs (default the whole square).
    pub bounds: Vec<f64>,
    /// `/GCS`: the geographic or projected coordinate system.
    pub gcs: Option<CoordinateSystem>,
    /// `/DCS`: the coordinate system values are displayed in.
    pub dcs: Option<CoordinateSystem>,
    /// `/PDU`: the preferred linear, area and angular display units.
    pub display_units: Vec<String>,
    /// `/GPTS`: the geographic points, latitude and longitude pairs.
    pub geo_points: Vec<f64>,
    /// `/LPTS`: the matching points in the unit square, x y pairs.
    pub local_points: Vec<f64>,
}

/// A geographic or projected coordinate system dictionary.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize)]
#[non_exhaustive]
pub struct CoordinateSystem {
    /// `/Type`: `GEOGCS` or `PROJCS`.
    pub kind: String,
    /// `/EPSG`: the EPSG code.
    pub epsg: Option<i64>,
    /// `/WKT`: the well-known-text description.
    pub wkt: Option<String>,
}

impl Measure {
    /// Read a measure dictionary; `resolve` loads an indirect value.
    pub(crate) fn from_dict(
        dict: &HashMap<String, Object>,
        resolve: &impl Fn(&Object) -> Object,
    ) -> Self {
        let get = |d: &HashMap<String, Object>, k: &str| d.get(k).map(resolve);
        let text = |o: Option<Object>| match o {
            Some(Object::String(s)) => Some(crate::text_string::decode_text_string(&s)),
            _ => None,
        };
        let numbers = |o: Option<Object>| match o {
            Some(Object::Array(a)) => a.iter().filter_map(|n| number(&resolve(n))).collect(),
            _ => Vec::new(),
        };
        let formats = |o: Option<Object>| match o {
            Some(Object::Array(a)) => a
                .iter()
                .filter_map(|f| match resolve(f) {
                    Object::Dictionary(f) => Some(NumberFormat::from_dict(&f, resolve)),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        let subtype = get(dict, "Subtype")
            .and_then(|s| s.as_name().map(str::to_string))
            .unwrap_or_else(|| "RL".to_string());
        match subtype.as_str() {
            "RL" => Measure::Rectilinear(RectilinearMeasure {
                scale_ratio: text(get(dict, "R")).unwrap_or_default(),
                x: formats(get(dict, "X")),
                y: formats(get(dict, "Y")),
                distance: formats(get(dict, "D")),
                area: formats(get(dict, "A")),
                angle: formats(get(dict, "T")),
                slope: formats(get(dict, "S")),
                origin: <[f64; 2]>::try_from(numbers(get(dict, "O"))).ok(),
                cyx: get(dict, "CYX").as_ref().and_then(number),
            }),
            "GEO" => {
                let system = |o: Option<Object>| match o {
                    Some(Object::Dictionary(cs)) => Some(CoordinateSystem {
                        kind: get(&cs, "Type")
                            .and_then(|t| t.as_name().map(str::to_string))
                            .unwrap_or_default(),
                        epsg: get(&cs, "EPSG").and_then(|e| e.as_integer()),
                        wkt: match get(&cs, "WKT") {
                            Some(Object::String(s)) => {
                                Some(String::from_utf8_lossy(&s).into_owned())
                            },
                            _ => None,
                        },
                    }),
                    _ => None,
                };
                let bounds = numbers(get(dict, "Bounds"));
                Measure::Geospatial(GeospatialMeasure {
                    bounds: if bounds.is_empty() {
                        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
                    } else {
                        bounds
                    },
                    gcs: system(get(dict, "GCS")),
                    dcs: system(get(dict, "DCS")),
                    display_units: match get(dict, "PDU") {
                        Some(Object::Array(a)) => a
                            .iter()
                            .filter_map(|u| u.as_name().map(str::to_string))
                            .collect(),
                        _ => Vec::new(),
                    },
                    geo_points: numbers(get(dict, "GPTS")),
                    local_points: numbers(get(dict, "LPTS")),
                })
            },
            other => Measure::Other(other.to_string()),
        }
    }
}

impl NumberFormat {
    fn from_dict(dict: &HashMap<String, Object>, resolve: &impl Fn(&Object) -> Object) -> Self {
        let get = |k: &str| dict.get(k).map(resolve);
        let text = |k: &str, default: &str| match get(k) {
            Some(Object::String(s)) => crate::text_string::decode_text_string(&s),
            _ => default.to_string(),
        };
        let name = |k: &str, default: &str| {
            get(k)
                .and_then(|n| n.as_name().map(str::to_string))
                .unwrap_or_else(|| default.to_string())
        };
        NumberFormat {
            unit: text("U", ""),
            conversion: get("C").as_ref().and_then(number).unwrap_or(1.0),
            fraction: name("F", "D"),
            precision: get("D").and_then(|d| d.as_integer()).unwrap_or(100),
            no_reduce: matches!(get("FD"), Some(Object::Boolean(true))),
            thousands: text("RT", ","),
            decimal: text("RD", "."),
            prefix: text("PS", " "),
            suffix: text("SS", " "),
            label_position: name("O", "S"),
        }
    }
}

fn number(o: &Object) -> Option<f64> {
    match o {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(r) => Some(*r),
        _ => None,
    }
}
