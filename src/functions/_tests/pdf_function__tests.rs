use super::*;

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

/// The test document with objects 3 and 4 both the integer 2, for
/// function entries given as indirect references.
fn doc_with_twos() -> PdfDocument {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "2",
        "2",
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

/// A type 2 function's /N and /FunctionType may be indirect (§7.3.10):
/// `/N 3 0 R` with object 3 the integer 2 is an exponent of 2, and an
/// indirect /FunctionType is the type it names.
#[test]
fn test_indirect_scalar_function_entries_are_resolved() {
    let doc = doc_with_twos();
    let type2 = |ftype: Object, n: Object| {
        Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), ftype),
            (
                "Domain".to_string(),
                Object::Array(vec![Object::Integer(0), Object::Integer(1)]),
            ),
            ("C0".to_string(), Object::Array(vec![Object::Real(0.0)])),
            ("C1".to_string(), Object::Array(vec![Object::Real(1.0)])),
            ("N".to_string(), n),
        ]))
    };
    let indirect_n =
        type2(Object::Integer(2), Object::Reference(crate::object::ObjectRef::new(3, 0)));
    assert!((eval(&indirect_n, &doc, &[0.5]) - 0.25).abs() < 1e-5);
    let indirect_type =
        type2(Object::Reference(crate::object::ObjectRef::new(4, 0)), Object::Integer(2));
    assert!((eval(&indirect_type, &doc, &[0.5]) - 0.25).abs() < 1e-5);
}

/// An m-input sampled function on a 2×…×2 grid with one output, whose
/// sample at corner `c` (bit i set = input i at 1) is `table[c]`.
fn sampled(m: usize, table: &[u8]) -> Object {
    let pairs = |v: [f64; 2]| -> Object {
        Object::Array(v.repeat(m).into_iter().map(Object::Real).collect())
    };
    let mut d = HashMap::new();
    d.insert("FunctionType".to_string(), Object::Integer(0));
    d.insert("Domain".to_string(), pairs([0.0, 1.0]));
    d.insert("Range".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)]));
    d.insert("Size".to_string(), Object::Array(vec![Object::Integer(2); m]));
    d.insert("BitsPerSample".to_string(), Object::Integer(8));
    Object::Stream {
        dict: d,
        data: bytes::Bytes::copy_from_slice(table),
    }
}

fn eval(f: &Object, doc: &PdfDocument, inputs: &[f32]) -> f32 {
    let prepared = prepare_function(f, doc);
    eval_pdf_function(f, doc, inputs, &prepared).unwrap()[0]
}

/// Table 40: without /C1 every output ends at 1.0, not only the first.
#[test]
fn test_type2_default_c1_fills_every_output() {
    let doc = doc();
    let zeros = Object::Array(vec![Object::Real(0.0); 3]);
    let dict = HashMap::from([
        ("FunctionType".to_string(), Object::Integer(2)),
        ("Domain".to_string(), Object::Array(vec![Object::Real(0.0), Object::Real(1.0)])),
        ("C0".to_string(), zeros),
        ("N".to_string(), Object::Integer(1)),
    ]);
    assert_eq!(eval_type2(&dict, &doc, &[1.0]), Some(vec![1.0, 1.0, 1.0]));
    assert_eq!(eval_type2(&dict, &doc, &[0.5]), Some(vec![0.5, 0.5, 0.5]));
}

/// §7.10.2: multilinear interpolation over any number of inputs; an
/// input on a grid point reads that point, one between reads both sides.
#[test]
fn test_sampled_function_interpolates_across_its_inputs() {
    let doc = doc();
    // Three inputs, sample = 30 × corner index.
    let table: Vec<u8> = (0..8u8).map(|c| c * 30).collect();
    let f = sampled(3, &table);
    assert!((eval(&f, &doc, &[1.0, 0.0, 1.0]) - 150.0 / 255.0).abs() < 1e-4, "corner 5");
    assert!((eval(&f, &doc, &[0.5, 0.0, 0.0]) - 15.0 / 255.0).abs() < 1e-4, "halfway 0–1");
    assert!(
        (eval(&f, &doc, &[0.5, 1.0, 0.5]) - 135.0 / 255.0).abs() < 1e-4,
        "mean of 2,3,6,7"
    );

    // Eight inputs: the inputs a caller leaves out are 0, on a grid point,
    // so a two-input evaluation reads four corners, not 256.
    let table: Vec<u8> = (0..=255u8).collect();
    let f = sampled(8, &table);
    assert!((eval(&f, &doc, &[1.0, 1.0]) - 3.0 / 255.0).abs() < 1e-4);
    assert!((eval(&f, &doc, &[1.0; 8]) - 1.0).abs() < 1e-4);
    assert!((eval(&f, &doc, &[0.5; 8]) - 127.5 / 255.0).abs() < 1e-4);
}

fn nums(v: &[f64]) -> Object {
    Object::Array(v.iter().map(|&x| Object::Real(x)).collect())
}

/// A one-output sampled function from its dictionary entries and samples.
fn sampled_with(entries: &[(&str, Object)], table: &[u8]) -> Object {
    Object::Stream {
        dict: entries
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect(),
        data: bytes::Bytes::copy_from_slice(table),
    }
}

fn eval_all(f: &Object, doc: &PdfDocument, inputs: &[f32]) -> Option<Vec<f32>> {
    eval_pdf_function(f, doc, inputs, &prepare_function(f, doc))
}

/// Table 39 lists the sample depths a sampled function may use — 1, 2, 4,
/// 8, 12, 16, 24 and 32 bits. A depth outside that list is not a sampled
/// function this reader can read the way its writer meant, so it is
/// refused rather than read at a guessed width.
#[test]
fn test_sampled_function_refuses_a_sample_depth_the_spec_does_not_list() {
    let doc = doc();
    let f = |bps: i64| {
        sampled_with(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", nums(&[0.0, 1.0])),
                ("Range", nums(&[0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(2)])),
                ("BitsPerSample", Object::Integer(bps)),
            ],
            &[0xFF, 0xFF, 0xFF, 0xFF],
        )
    };
    assert!(eval_all(&f(4), &doc, &[1.0]).is_some(), "4 bits is listed");
    assert_eq!(eval_all(&f(3), &doc, &[1.0]), None, "3 bits is not");
    assert_eq!(eval_all(&f(7), &doc, &[1.0]), None, "7 bits is not");
}

/// Only the inputs whose dimension has two or more samples spread the
/// interpolation corners; an input of one sample always reads that
/// sample. So a function of many inputs, most of a single sample, is as
/// cheap as one of few, and is evaluated.
#[test]
fn test_sampled_function_of_many_inputs_of_one_sample_each_is_evaluated() {
    let doc = doc();
    let mut size = vec![Object::Integer(2)];
    size.extend(std::iter::repeat_n(Object::Integer(1), 11));
    let f = sampled_with(
        &[
            ("FunctionType", Object::Integer(0)),
            ("Domain", nums(&[0.0, 1.0].repeat(12))),
            ("Range", nums(&[0.0, 1.0])),
            ("Size", Object::Array(size)),
            ("BitsPerSample", Object::Integer(8)),
        ],
        &[0, 255],
    );
    let out = eval_all(&f, &doc, &[0.5; 12]).expect("twelve inputs, one interpolating");
    assert!((out[0] - 0.5).abs() < 1e-4, "got {out:?}");
}

/// §7.10.2 puts no bound on a sampled function's output count; a function
/// of nine outputs gives nine values.
#[test]
fn test_sampled_function_gives_every_one_of_many_outputs() {
    let doc = doc();
    let f = sampled_with(
        &[
            ("FunctionType", Object::Integer(0)),
            ("Domain", nums(&[0.0, 1.0])),
            ("Range", nums(&[0.0, 1.0].repeat(9))),
            ("Size", Object::Array(vec![Object::Integer(2)])),
            ("BitsPerSample", Object::Integer(8)),
        ],
        &[[0u8; 9], [255u8; 9]].concat(),
    );
    let out = eval_all(&f, &doc, &[1.0]).expect("nine outputs");
    assert_eq!(out, vec![1.0; 9]);
}

/// Table 39: /Encode holds two numbers per input and /Decode two per
/// output. One that holds fewer leaves a dimension with no mapping, so
/// the function is refused rather than given a mapping the file did not
/// state; entries past the ones needed are not read.
#[test]
fn test_sampled_function_refuses_a_short_encode_or_decode_and_ignores_extra_entries() {
    let doc = doc();
    let f = |extra: (&str, Object)| {
        sampled_with(
            &[
                ("FunctionType", Object::Integer(0)),
                ("Domain", nums(&[0.0, 1.0])),
                ("Range", nums(&[0.0, 1.0])),
                ("Size", Object::Array(vec![Object::Integer(2)])),
                ("BitsPerSample", Object::Integer(8)),
                extra,
            ],
            &[0, 255],
        )
    };
    assert_eq!(eval_all(&f(("Encode", nums(&[0.0]))), &doc, &[1.0]), None);
    assert_eq!(eval_all(&f(("Decode", nums(&[0.0]))), &doc, &[1.0]), None);
    let long = f(("Encode", nums(&[0.0, 1.0, 5.0, 5.0])));
    assert_eq!(eval_all(&long, &doc, &[1.0]), Some(vec![1.0]));
}

/// Table 39: a stitching function of k subfunctions has k − 1 bounds.
/// Bounds past those are not read, so every input reaches a subfunction;
/// fewer bounds than that cannot divide the domain, and the function is
/// refused at every input, not only at some.
#[test]
fn test_stitching_function_reads_the_bounds_its_functions_need() {
    let doc = doc();
    let piece = Object::Dictionary(HashMap::from([
        ("FunctionType".to_string(), Object::Integer(2)),
        ("Domain".to_string(), nums(&[0.0, 1.0])),
        ("C0".to_string(), nums(&[0.25])),
        ("C1".to_string(), nums(&[0.25])),
        ("N".to_string(), Object::Integer(1)),
    ]));
    let f = Object::Dictionary(HashMap::from([
        ("FunctionType".to_string(), Object::Integer(3)),
        ("Domain".to_string(), nums(&[0.0, 1.0])),
        ("Functions".to_string(), Object::Array(vec![piece])),
        ("Bounds".to_string(), nums(&[0.5])),
        ("Encode".to_string(), nums(&[0.0, 1.0, 0.0, 1.0])),
    ]));
    assert_eq!(eval_all(&f, &doc, &[0.25]), Some(vec![0.25]));
    assert_eq!(eval_all(&f, &doc, &[0.75]), Some(vec![0.25]), "the extra bound is not read");
    let two = |bounds: &[f64]| {
        let piece = |c: f64| {
            Object::Dictionary(HashMap::from([
                ("FunctionType".to_string(), Object::Integer(2)),
                ("Domain".to_string(), nums(&[0.0, 1.0])),
                ("C0".to_string(), nums(&[c])),
                ("C1".to_string(), nums(&[c])),
                ("N".to_string(), Object::Integer(1)),
            ]))
        };
        Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), Object::Integer(3)),
            ("Domain".to_string(), nums(&[0.0, 1.0])),
            ("Functions".to_string(), Object::Array(vec![piece(0.25), piece(0.75)])),
            ("Bounds".to_string(), nums(bounds)),
            ("Encode".to_string(), nums(&[0.0, 1.0, 0.0, 1.0])),
        ]))
    };
    let f = two(&[0.5, 1.0]);
    assert_eq!(eval_all(&f, &doc, &[1.0]), Some(vec![0.75]), "a bound at the end is not read");
    let f = two(&[]);
    assert_eq!(eval_all(&f, &doc, &[0.25]), None);
    assert_eq!(eval_all(&f, &doc, &[0.75]), None);
}

/// A stitching function's subdomains run upward from its /Domain's first
/// value to its second; a /Domain whose ends are reversed or not finite
/// orders no subdomains and the function is refused.
#[test]
fn test_stitching_function_with_a_reversed_domain_is_refused() {
    let doc = doc();
    let piece = Object::Dictionary(HashMap::from([
        ("FunctionType".to_string(), Object::Integer(2)),
        ("Domain".to_string(), nums(&[0.0, 1.0])),
        ("N".to_string(), Object::Integer(1)),
    ]));
    let f = |domain: &[f64]| {
        Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), Object::Integer(3)),
            ("Domain".to_string(), nums(domain)),
            ("Functions".to_string(), Object::Array(vec![piece.clone()])),
            ("Bounds".to_string(), nums(&[])),
            ("Encode".to_string(), nums(&[0.0, 1.0])),
        ]))
    };
    assert!(eval_all(&f(&[0.0, 1.0]), &doc, &[0.25]).is_some());
    assert_eq!(eval_all(&f(&[1.0, 0.0]), &doc, &[0.25]), None);
}

/// §7.3.10: a number inside a function's arrays may itself be an indirect
/// object — `/Bounds [3 0 R]` is the bound object 3 holds, not 0.
#[test]
fn test_indirect_numbers_inside_function_arrays_are_resolved() {
    // Objects 3 and 4 hold 2; a bound of 2 inside a [0 4] domain.
    let doc = doc_with_twos();
    let piece = |c: f64| {
        Object::Dictionary(HashMap::from([
            ("FunctionType".to_string(), Object::Integer(2)),
            ("Domain".to_string(), nums(&[0.0, 1.0])),
            ("C0".to_string(), nums(&[c])),
            ("C1".to_string(), nums(&[c])),
            ("N".to_string(), Object::Integer(1)),
        ]))
    };
    let f = Object::Dictionary(HashMap::from([
        ("FunctionType".to_string(), Object::Integer(3)),
        ("Domain".to_string(), nums(&[0.0, 4.0])),
        ("Functions".to_string(), Object::Array(vec![piece(0.25), piece(0.75)])),
        (
            "Bounds".to_string(),
            Object::Array(vec![Object::Reference(crate::object::ObjectRef::new(3, 0))]),
        ),
        ("Encode".to_string(), nums(&[0.0, 1.0, 0.0, 1.0])),
    ]));
    assert_eq!(eval_all(&f, &doc, &[1.0]), Some(vec![0.25]), "below the bound of 2");
    assert_eq!(eval_all(&f, &doc, &[3.0]), Some(vec![0.75]), "above it");
}

fn numbers(count: usize, value: i64) -> Object {
    Object::Array(vec![Object::Integer(value); count])
}

fn function(entries: &[(&str, Object)]) -> HashMap<String, Object> {
    let mut dict = HashMap::from([("Domain".to_string(), domain_of(1))]);
    dict.extend(entries.iter().map(|(key, v)| (key.to_string(), v.clone())));
    dict
}

fn domain_of(inputs: usize) -> Object {
    Object::Array(vec![[Object::Integer(0), Object::Integer(1)]; inputs].concat())
}

/// Annex C, Table C.1: a colour has at most 32 components. A function of more
/// outputs, in whichever way it states them, is refused and said, not computed
/// for every colour of a shading.
#[test]
fn test_a_function_of_more_outputs_than_a_colour_has_is_refused() {
    let doc = doc();
    let exponential = |outputs: usize| {
        Object::Dictionary(function(&[
            ("FunctionType", Object::Integer(2)),
            ("C0", numbers(outputs, 0)),
            ("C1", numbers(outputs, 1)),
            ("N", Object::Integer(1)),
        ]))
    };
    let sampled = |outputs: usize| Object::Stream {
        dict: function(&[
            ("FunctionType", Object::Integer(0)),
            ("Size", numbers(1, 2)),
            ("BitsPerSample", Object::Integer(8)),
            ("Range", domain_of(outputs)),
        ]),
        data: [vec![0u8; outputs], vec![255; outputs]].concat().into(),
    };
    let array = |members: usize| Object::Array(vec![exponential(1); members]);
    let stitched = |outputs: usize| {
        Object::Dictionary(function(&[
            ("FunctionType", Object::Integer(3)),
            ("Functions", Object::Array(vec![exponential(outputs)])),
            ("Bounds", numbers(0, 0)),
            ("Encode", domain_of(1)),
        ]))
    };
    let evaluate = |f: &Object| eval_pdf_function(f, &doc, &[0.5], &prepare_function(f, &doc));
    for of in [
        &exponential as &dyn Fn(usize) -> Object,
        &sampled,
        &array,
        &stitched,
    ] {
        let out = evaluate(&of(32)).expect("32 outputs");
        assert_eq!(out.len(), 32);
        assert!(out.iter().all(|v| (v - 0.5).abs() < 1e-6), "{out:?}");
        assert_eq!(evaluate(&of(33)), None);
    }
}

/// A stitching function's pieces are bounded too: its arrays are read for
/// every colour.
#[test]
fn test_a_stitching_function_of_too_many_pieces_is_refused() {
    let doc = doc();
    let piece = Object::Dictionary(function(&[
        ("FunctionType", Object::Integer(2)),
        ("N", Object::Integer(1)),
    ]));
    let stitched = |pieces: usize| {
        Object::Dictionary(function(&[
            ("FunctionType", Object::Integer(3)),
            ("Functions", Object::Array(vec![piece.clone(); pieces])),
            ("Bounds", numbers(pieces - 1, 1)),
            ("Encode", domain_of(pieces)),
        ]))
    };
    let evaluate = |f: &Object| eval_pdf_function(f, &doc, &[0.5], &prepare_function(f, &doc));
    assert_eq!(evaluate(&stitched(MAX_STITCHED_FUNCTIONS)), Some(vec![0.5]));
    assert_eq!(evaluate(&stitched(MAX_STITCHED_FUNCTIONS + 1)), None);
}

/// What a function and those in it keep prepared is bounded as a whole.
#[test]
fn test_a_function_that_holds_too_much_is_refused() {
    let doc = doc();
    let sampled = Object::Stream {
        dict: function(&[
            ("FunctionType", Object::Integer(0)),
            ("Size", numbers(1, 2)),
            ("BitsPerSample", Object::Integer(8)),
            ("Range", domain_of(1)),
        ]),
        data: vec![0, 255].into(),
    };
    let stitched = Object::Dictionary(function(&[
        ("FunctionType", Object::Integer(3)),
        ("Functions", Object::Array(vec![sampled.clone()])),
        ("Bounds", numbers(0, 0)),
        ("Encode", domain_of(1)),
    ]));
    let needed = {
        let room = Room::of(MAX_PREPARED_BYTES);
        prepare_within(&stitched, &doc, &room);
        let left = *room.left.lock_or_recover();
        MAX_PREPARED_BYTES - left
    };
    let within = |f: &Object, bytes: usize| {
        let prepared = prepare_within(f, &doc, &Room::of(bytes));
        eval_pdf_function(f, &doc, &[1.0], &prepared)
    };
    assert_eq!(within(&sampled, 2), Some(vec![1.0]));
    assert_eq!(within(&sampled, 1), None);
    assert_eq!(within(&stitched, needed + 2), Some(vec![1.0]));
    assert_eq!(within(&stitched, needed + 1), None, "no room for the samples of its piece");
    assert_eq!(within(&stitched, needed - 1), None);
}

/// Bounds that do not ascend, as a damaged file may have them: the piece is
/// the first whose bound is past the input.
#[test]
fn test_the_piece_of_an_input_is_the_first_that_ends_past_it() {
    let doc = doc();
    let constant = |value: i64| {
        Object::Dictionary(function(&[
            ("FunctionType", Object::Integer(2)),
            ("C0", numbers(1, value)),
            ("C1", numbers(1, value)),
            ("N", Object::Integer(1)),
        ]))
    };
    let stitched = Object::Dictionary(function(&[
        ("FunctionType", Object::Integer(3)),
        ("Functions", Object::Array((0..4).map(constant).collect())),
        ("Bounds", Object::Array([0.5, 0.25, 0.75].map(Object::Real).to_vec())),
        ("Encode", domain_of(4)),
    ]));
    let prepared = prepare_function(&stitched, &doc);
    for (x, piece) in [
        (0.0, 0.0),
        (0.3, 0.0),
        (0.5, 2.0),
        (0.74, 2.0),
        (0.75, 3.0),
        (1.0, 3.0),
    ] {
        for prepared in [&prepared, &PreparedFunction::Nothing] {
            assert_eq!(
                eval_pdf_function(&stitched, &doc, &[x], prepared),
                Some(vec![piece]),
                "{x}"
            );
        }
    }
}

/// The pieces that name one function share what is prepared of it, and a
/// calculator's program counts with the rest.
#[test]
fn test_pieces_that_name_one_function_share_it() {
    const PIECES: usize = 64;
    let program = format!("{{ {} }}", "0 add ".repeat(10_000));
    let body = format!(
        "<< /FunctionType 4 /Domain [0 1] /Range [0 1] /Length {} >>\nstream\n{program}\nendstream",
        program.len()
    );
    let pdf = format!(
        "%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n\
         2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n\
         3 0 obj\n{body}\nendobj\ntrailer\n<< /Size 4 /Root 1 0 R >>\n%%EOF"
    );
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).expect("open");
    let calculator = Object::Reference(crate::object::ObjectRef::new(3, 0));
    let bounds = (1..PIECES).map(|k| Object::Real(k as f64 / PIECES as f64));
    let stitched = Object::Dictionary(function(&[
        ("FunctionType", Object::Integer(3)),
        ("Functions", Object::Array(vec![calculator.clone(); PIECES])),
        ("Bounds", Object::Array(bounds.collect())),
        ("Encode", domain_of(PIECES)),
    ]));
    let taken = |f: &Object, points: &[f32]| {
        let room = Room::of(MAX_PREPARED_BYTES);
        let prepared = prepare_within(f, &doc, &room);
        for &x in points {
            assert!(eval_pdf_function(f, &doc, &[x], &prepared).is_some(), "{x}");
        }
        let left = *room.left.lock_or_recover();
        MAX_PREPARED_BYTES - left
    };
    let points: Vec<f32> = (0..PIECES)
        .map(|k| (k as f32 + 0.5) / PIECES as f32)
        .collect();
    let one = taken(&stitched, &points[..1]);
    assert_eq!(taken(&stitched, &points), one);
    // The text, and at least as much for its 20,000 instructions.
    let of_arrays = taken(&stitched, &[]);
    assert!(one - of_arrays > program.len() + 20_000 * 8, "{one} {of_arrays}");

    let within = |bytes: usize| {
        let prepared = prepare_within(&stitched, &doc, &Room::of(bytes));
        eval_pdf_function(&stitched, &doc, &[0.0], &prepared)
    };
    assert_eq!(within(one), Some(vec![0.0]));
    assert_eq!(within(one - 1), None);
}

/// Every point of a shading evaluates its function: the arrays of a stitching
/// function of many pieces are not read again for each.
#[test]
fn test_the_arrays_of_a_stitching_function_are_read_once() {
    let doc = doc();
    let constant = Object::Dictionary(function(&[
        ("FunctionType", Object::Integer(2)),
        ("N", Object::Integer(1)),
    ]));
    let pieces = MAX_STITCHED_FUNCTIONS;
    let nested = (1..MAX_FUNCTION_DEPTH - 1).fold(constant.clone(), |inner, _| {
        let mut functions = vec![Object::Null; pieces - 1];
        functions.push(inner);
        Object::Dictionary(function(&[
            ("FunctionType", Object::Integer(3)),
            ("Functions", Object::Array(functions)),
            ("Bounds", numbers(pieces - 1, 0)),
            ("Encode", domain_of(pieces)),
        ]))
    });
    crate::work::reset();
    let prepared = prepare_function(&nested, &doc);
    for _ in 0..3 {
        assert_eq!(eval_pdf_function(&nested, &doc, &[0.5], &prepared), Some(vec![0.5]));
    }
    let levels = MAX_FUNCTION_DEPTH - 2;
    assert_eq!(crate::work::count(crate::work::Work::StitchingReads), levels);
}
