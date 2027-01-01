//! Two-pass PDF signing: appends an incremental update with a CMS/PKCS#7
//! signature over the ByteRange-covered portions of the document.
//!
//! ## Protocol (ISO 32000-1:2008 §12.8.1)
//!
//! 1. Append a new `obj` containing the signature dictionary with:
//!    - A fixed-width `/ByteRange [AAAAAAAAAA BBBBBBBBBB CCCCCCCCCC DDDDDDDDDD]`
//!      placeholder (each number occupies exactly 10 characters so the total
//!      field width is constant across both passes).
//!    - A zero-padded `/Contents <000...000>` placeholder whose size is
//!      `estimated_size * 2 + 2` (hex encoding + angle brackets).
//!    - The standard `/Filter /SubFilter /M` entries.
//! 2. Append a minimal xref section and trailer pointing back to the
//!    existing catalog (`/Root`) and previous xref (`/Prev`).
//! 3. Locate the `/Contents` placeholder offset; calculate the actual
//!    ByteRange from the total output length and that offset.
//! 4. Patch the ByteRange placeholder in-place (same total width, trailing
//!    spaces absorb the difference in decimal-digit count).
//! 5. Extract the two signed byte ranges; call `PdfSigner::sign`; insert
//!    the hex-encoded signature into the `/Contents` placeholder.

use super::signer::{pdf_text_hex, PdfSigner};
use super::signing_target::{SignPlan, SignTarget};
use super::types::{SignOptions, SigningCredentials};
use crate::error::{Error, Result};

// ─── Width constants ────────────────────────────────────────────────────────
//
// Each of the four ByteRange numbers occupies exactly BR_FIELD_W characters
// (right-justified, space-padded on the left). Keeping the width fixed means
// the total text produced by pass 1 is identical in length to pass 2, so
// /Contents offsets don't shift between passes.

const BR_FIELD_W: usize = 10;
const BR_PLACEHOLDER: &str = "0000000000 0000000000 0000000000 0000000000";

// ─── Public entry point ──────────────────────────────────────────────────────

/// Append a digital signature to `pdf_data` as an incremental update and
/// return the signed PDF bytes.
///
/// `credentials` must carry a valid X.509 certificate **and** private key
/// (e.g. loaded via [`SigningCredentials::from_pem`] or
/// [`SigningCredentials::from_pkcs12`]).
///
/// # Errors
///
/// Returns an error if:
/// - the existing PDF bytes do not contain a parseable `startxref` or
///   `/Root` entry (corrupted / not a PDF),
/// - the private key cannot be used to sign (wrong format or corrupted), or
/// - the estimated signature size is too small for the produced CMS blob, or
/// - `opts` asks for a visible appearance or an embedded timestamp, which
///   are not implemented ([`Error::Unsupported`]).
pub fn sign_pdf_bytes(
    pdf_data: &[u8],
    credentials: &SigningCredentials,
    opts: SignOptions,
) -> Result<Vec<u8>> {
    sign_pdf_bytes_targeted(pdf_data, credentials, opts, &SignTarget::new())
}

/// [`sign_pdf_bytes`] with a say in where the signature goes and whether it
/// certifies the document: into an existing empty signature field, with its
/// seed values (ISO 32000-1:2008 §12.7.4.5, Table 234) checked against
/// `opts` and its lock (Table 233) recorded in the signature's FieldMDP
/// transform (§12.8.2.4); and as a certification signature (§12.8.2.2) whose
/// DocMDP transform says what may change afterwards.
///
/// # Errors
///
/// Every error of [`sign_pdf_bytes`], and an error when the named field does
/// not exist, is not a signature field, is already signed, or is not an
/// indirect object; when a constraint its seed values make required cannot
/// be met; and when a certification would not be the document's first
/// signature.
pub fn sign_pdf_bytes_targeted(
    pdf_data: &[u8],
    credentials: &SigningCredentials,
    opts: SignOptions,
    target: &SignTarget,
) -> Result<Vec<u8>> {
    // Legacy adbe.pkcs7.detached path — CMS via PdfSigner::sign.
    let signer = PdfSigner::new(credentials.clone(), opts);
    sign_pdf_bytes_with(pdf_data, signer, target, &|s, sb| s.sign(sb))
}

/// Thin wrapper over [`sign_pdf_bytes_with_cms`] that discards the CMS
/// blob — the byte-for-byte-unchanged legacy entry point.
fn sign_pdf_bytes_with(
    pdf_data: &[u8],
    signer: PdfSigner,
    target: &SignTarget,
    cms_fn: &dyn Fn(&PdfSigner, &[u8]) -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    sign_pdf_bytes_with_cms(pdf_data, signer, target, cms_fn).map(|(out, _cms)| out)
}

/// The shared byte-range / incremental-update assembler. The CMS blob
/// is produced by `cms_fn` — the *only* variation point between the
/// legacy and PAdES paths; the byte-range math is identical (and must
/// stay so).
///
/// Returns `(signed_pdf, contents_string)`. `contents_string` is the
/// exact byte string stored in `/Contents` (the CMS DER **plus the
/// zero-padding** that fills the fixed-width placeholder) — i.e. the
/// literal value a reader's PDF parser hex-decodes. The B-LT path keys
/// its DSS `/VRI` off `SHA-1(contents_string)`; computing it here from
/// the same bytes the reader will (`SignatureInfo::contents`, used by
/// `classify_pades_level`) makes the write-side and read-side keys
/// identical *by construction* — and avoids `enumerate_signatures`,
/// which only surfaces AcroForm-linked fields, not the bare
/// `/Type /Sig` object this minimal incremental update emits.
fn sign_pdf_bytes_with_cms(
    pdf_data: &[u8],
    signer: PdfSigner,
    target: &SignTarget,
    cms_fn: &dyn Fn(&PdfSigner, &[u8]) -> Result<Vec<u8>>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    // A request the signer would silently drop must fail, not succeed.
    signer.options().ensure_supported()?;
    // ── 1–6. The incremental update, with placeholders and ByteRange ──────
    let SignatureUpdate {
        mut output,
        contents_abs,
        byte_range,
    } = assemble_signature_update(
        pdf_data,
        &|doc| SignPlan::resolve(doc, signer.options(), target),
        &|obj_num, plan| build_sig_dict_text(&signer, obj_num, plan),
        signer.placeholder_size(),
    )?;

    // ── 7. Extract signed bytes and sign ─────────────────────────────────
    let signed_bytes =
        super::byterange::ByteRangeCalculator::extract_signed_bytes(&output, &byte_range)?;
    let cms_blob = cms_fn(&signer, &signed_bytes)?;

    // ── 8. Insert signature ───────────────────────────────────────────────
    signer.insert_signature(&mut output, contents_abs, &cms_blob)?;

    // The `/Contents` *value* a reader parses is the CMS DER followed by
    // the zero-padding that fills the fixed-width hex placeholder
    // (`insert_signature` pads with `'0'` hex chars ⇒ `0x00` bytes).
    // `(placeholder_size - 2) / 2` is that decoded length in bytes
    // (`< … >` minus the two angle brackets, two hex chars per byte).
    let contents_len = (signer.placeholder_size() - 2) / 2;
    let mut contents_string = cms_blob;
    contents_string.resize(contents_len, 0);

    Ok((output, contents_string))
}

/// Sign a PDF at a PAdES baseline level — the
/// level-driven public entry point that ties the pieces together
/// (ETSI EN 319 142-1 §5). Reuses the proven byte-range assembler
/// verbatim; B-B/B-T differ only in the CMS builder, B-LT adds the DSS
/// as a *second* incremental update so the B-T signature byte-range is
/// untouched, and B-LTA adds a `/DocTimeStamp`
/// (ETSI.RFC3161) over the whole file incl. the DSS as a *third*
/// incremental update (ETSI EN 319 142-1 §5).
///
/// `timestamper` (required for `BT`/`BLt`/`BLta`) returns the RFC 3161
/// token over the supplied digest input — an offline pre-fetched token
/// or a live TSA call by the caller. `material` is the DSS validation
/// set for `BLt`/`BLta`.
///
/// # Errors
/// - [`Error::Unsupported`] — `BT`/`BLt`/`BLta` without a `timestamper`.
/// - [`Error::InvalidPdf`] — unparseable PDF / signature.
#[allow(clippy::too_many_arguments)]
pub fn sign_pdf_bytes_pades(
    pdf_data: &[u8],
    credentials: &SigningCredentials,
    opts: SignOptions,
    level: crate::signatures::PadesLevel,
    timestamper: Option<&dyn Fn(&[u8]) -> Result<Vec<u8>>>,
    material: &crate::signatures::RevocationMaterial,
) -> Result<Vec<u8>> {
    use crate::signatures::PadesLevel;

    // B-T, B-LT and B-LTA all need an RFC 3161 token source (B-LTA's
    // document timestamp included). The source is carried by pattern so the
    // levels that need it cannot run without it.
    let required_timestamper = match (level, timestamper) {
        (PadesLevel::BB, _) => None,
        (_, Some(ts)) => Some(ts),
        (_, None) => return Err(missing_timestamper()),
    };

    let dts_size = opts.estimated_size.max(8192);
    // Every PAdES level signs a CAdES container (the ESS
    // signing-certificate-v2 attribute), which the signature dictionary
    // names as ETSI.CAdES.detached; adbe.pkcs7.detached is the PKCS#7 one.
    let opts = SignOptions {
        sub_filter: crate::signatures::SignatureSubFilter::CadesDetached,
        ..opts
    };
    let signer = PdfSigner::new(credentials.clone(), opts);
    let (signed, contents_string) = match level {
        PadesLevel::BB => {
            sign_pdf_bytes_with_cms(pdf_data, signer, &SignTarget::new(), &|s, sb| s.sign_pades(sb))
        },
        PadesLevel::BT | PadesLevel::BLt | PadesLevel::BLta => {
            let ts = required_timestamper.ok_or_else(missing_timestamper)?;
            sign_pdf_bytes_with_cms(pdf_data, signer, &SignTarget::new(), &|s, sb| {
                s.sign_pades_t(sb, ts)
            })
        },
    }?;

    if level == PadesLevel::BB || level == PadesLevel::BT {
        return Ok(signed);
    }

    // B-LT: append the DSS as a SECOND incremental update keyed by the
    // signature's uppercase-hex SHA-1(/Contents) (the B-T byte range is
    // a strict prefix and stays valid). The
    // VRI key is computed over the *padded* /Contents byte string the
    // assembler returned — byte-identical to what a reader parses into
    // `SignatureInfo::contents` and feeds to `classify_pades_level`, so
    // the write-side and read-side keys match by construction. (Using
    // `enumerate_signatures` here would yield an empty VRI set —
    // silently degrading B-LT — for the bare `/Type /Sig` object this
    // path emits, since it only surfaces AcroForm-linked fields.)
    let doc = crate::document::PdfDocument::from_bytes(signed.clone())?;
    let keys: Vec<String> = crate::signatures::pades::vri_key(&contents_string)
        .into_iter()
        .collect();
    let blt = crate::signatures::pades::append_dss(&signed, &doc, material, &keys)?;

    if level == PadesLevel::BLt {
        return Ok(blt);
    }

    // B-LTA = B-LT + a `/DocTimeStamp` (ETSI.RFC3161) over the whole
    // file *including* the DSS, as a third incremental update — so the
    // archival timestamp covers the signature and its validation
    // material (ETSI EN 319 142-1 §5).
    let ts = required_timestamper.ok_or_else(missing_timestamper)?;
    append_doc_timestamp(&blt, ts, dts_size)
}

fn missing_timestamper() -> Error {
    Error::Unsupported("PAdES-B-T/B-LT/B-LTA require a timestamper (RFC 3161 token source)".into())
}

// ─── Text builders ───────────────────────────────────────────────────────────

fn build_sig_dict_text(signer: &PdfSigner, obj_num: u64, plan: &SignPlan) -> Result<String> {
    let opts = signer.options();
    let contents_placeholder = signer.generate_contents_placeholder();

    let mut dict = format!(
        "{} 0 obj\n<< /Type /Sig\n/Filter /Adobe.PPKLite\n/SubFilter /{}\n",
        obj_num,
        opts.sub_filter.as_pdf_name(),
    );

    // Fixed-width ByteRange placeholder — patched in step 5.
    // The string inside [...] must exactly match BR_PLACEHOLDER so that
    // patch_byterange can find and replace it.
    dict.push_str(&format!("/ByteRange [{}]\n", BR_PLACEHOLDER));

    // /Contents: the '<' here is exactly what find_contents_offset_in_text looks for
    dict.push_str(&format!("/Contents {}\n", contents_placeholder));

    // Table 252: `adbe.x509.rsa_sha1` carries the certificate in /Cert.
    if opts.sub_filter == crate::signatures::SignatureSubFilter::X509RsaSha1 {
        let hex: String = signer
            .certificate_der()
            .iter()
            .map(|b| format!("{b:02X}"))
            .collect();
        dict.push_str(&format!("/Cert <{hex}>\n"));
    }

    // §12.8.1: a signature dictionary with a byte range holds only direct
    // objects, so the transforms are written out here and not referred to.
    let mut transforms: Vec<String> = Vec::new();
    if let Some(permission) = plan.certification {
        // Table 253 and Table 254; the object analysed is implicit for DocMDP.
        transforms.push(format!(
            "<< /Type /SigRef /TransformMethod /DocMDP /TransformParams << /Type \
             /TransformParams /P {} /V /1.2 >> >>",
            permission.p()
        ));
    }
    if let Some(lock) = &plan.lock {
        // §12.8.2.4: the action and fields are copied from the field's lock;
        // Table 253 requires /Data, the catalog, for FieldMDP.
        let fields = if lock.action == "All" {
            String::new()
        } else {
            let names: Vec<String> = lock
                .fields
                .iter()
                .map(|name| {
                    let hex: String = name.iter().map(|b| format!("{b:02X}")).collect();
                    format!("<{hex}>")
                })
                .collect();
            format!(" /Fields [{}]", names.join(" "))
        };
        transforms.push(format!(
            "<< /Type /SigRef /TransformMethod /FieldMDP /TransformParams << /Type \
             /TransformParams /Action /{}{} /V /1.2 >> /Data {} {} R >>",
            lock.action, fields, plan.root.id, plan.root.gen
        ));
    }
    if !transforms.is_empty() {
        dict.push_str(&format!("/Reference [{}]\n", transforms.join(" ")));
    }

    if let Some(ref r) = opts.reason {
        dict.push_str(&format!("/Reason {}\n", pdf_text_hex(r)));
    }
    if let Some(ref l) = opts.location {
        dict.push_str(&format!("/Location {}\n", pdf_text_hex(l)));
    }
    if let Some(ref n) = opts.name {
        dict.push_str(&format!("/Name {}\n", pdf_text_hex(n)));
    }
    if let Some(ref c) = opts.contact_info {
        dict.push_str(&format!("/ContactInfo {}\n", pdf_text_hex(c)));
    }

    dict.push_str(&format!("/M ({})\n", crate::pdf_date::format_pdf_date_at(opts.signing_time)?));
    dict.push_str(">>\nendobj\n");
    Ok(dict)
}

/// Build a `/Type /DocTimeStamp` dictionary (PAdES-B-LTA, ETSI EN
/// 319 142-1 §5 / ISO 32000-2 §12.8.5): a `SubFilter /ETSI.RFC3161`
/// object whose `/Contents` is a bare RFC 3161 timestamp token over the
/// `/ByteRange`-covered bytes — *no* CMS SignerInfo, *no* signer
/// certificate. Same fixed-width placeholders as `build_sig_dict_text`.
fn build_doctimestamp_dict_text(obj_num: u64, contents_placeholder: &str) -> String {
    let mut dict = format!(
        "{} 0 obj\n<< /Type /DocTimeStamp\n/Filter /Adobe.PPKLite\n/SubFilter /ETSI.RFC3161\n",
        obj_num,
    );
    dict.push_str(&format!("/ByteRange [{}]\n", BR_PLACEHOLDER));
    dict.push_str(&format!("/Contents {}\n", contents_placeholder));
    dict.push_str(&format!("/M ({})\n", format_pdf_date()));
    dict.push_str(">>\nendobj\n");
    dict
}

/// Append a PAdES-B-LTA document timestamp as a further incremental
/// update over `pdf_data` (which already carries the B-T signature and
/// the B-LT DSS). The whole current file is the `/ByteRange`-covered
/// region, so the timestamp protects the signature *and* its DSS
/// (archival LTV). `timestamper` returns the
/// RFC 3161 token over the supplied digest input (same closure contract
/// as B-T). The byte-range math is the proven protocol from
/// [`sign_pdf_bytes_with_cms`], replicated standalone so that function
/// stays as it is.
fn append_doc_timestamp(
    pdf_data: &[u8],
    timestamper: &dyn Fn(&[u8]) -> Result<Vec<u8>>,
    est_size: usize,
) -> Result<Vec<u8>> {
    let calc = super::byterange::ByteRangeCalculator::with_placeholder_size(est_size * 2 + 2);
    let placeholder = calc.generate_placeholder();
    let SignatureUpdate {
        mut output,
        contents_abs,
        byte_range,
    } = assemble_signature_update(
        pdf_data,
        &SignPlan::plain,
        &|obj_num, _plan| Ok(build_doctimestamp_dict_text(obj_num, &placeholder)),
        calc.placeholder_size(),
    )?;

    let signed_bytes =
        super::byterange::ByteRangeCalculator::extract_signed_bytes(&output, &byte_range)?;
    let token = timestamper(&signed_bytes)?;
    let token_hex: String = token.iter().map(|b| format!("{b:02X}")).collect();
    calc.insert_signature(&mut output, contents_abs, &token_hex)?;
    Ok(output)
}

/// An incremental update carrying a signature (or document timestamp)
/// dictionary whose `/ByteRange` is already patched and whose `/Contents`
/// placeholder, at `contents_abs`, still waits for the signature.
struct SignatureUpdate {
    output: Vec<u8>,
    contents_abs: usize,
    byte_range: [i64; 4],
}

/// Append to `pdf_data` an incremental update holding the dictionary
/// `build_dict` writes as object `obj_num`, **and** the signature field that
/// makes it a signature a reader can find.
///
/// ISO 32000-1:2008 §12.7.4.5: "A signature field (PDF 1.3) is a form field
/// that contains a digital signature ... The field type (FT) shall be Sig, and
/// the field value (V), if present, shall be a signature dictionary containing
/// the signature". A dictionary nothing refers to is not a signature to any
/// reader, however well it verifies; see [`signature_field_objects`].
///
/// `contents_size` is the width of the `/Contents` placeholder, brackets
/// included. The `/ByteRange` covers the whole update but that placeholder.
fn assemble_signature_update(
    pdf_data: &[u8],
    resolve_plan: &dyn Fn(&crate::document::PdfDocument) -> Result<SignPlan>,
    build_dict: &dyn Fn(u64, &SignPlan) -> Result<String>,
    contents_size: usize,
) -> Result<SignatureUpdate> {
    // The revision this update extends, read as a reader reads it: the
    // previous cross-reference offset and trailer come from the parsed
    // document, not from a scan of the file's last few kilobytes (§7.5.6).
    let doc = crate::document::PdfDocument::from_bytes(pdf_data.to_vec())?;
    let prev_startxref = super::incremental::previous_xref_offset(pdf_data)?;
    let sig_num = doc
        .trailer()
        .as_dict()
        .and_then(|t| t.get("Size"))
        .and_then(|s| s.as_integer())
        .and_then(|s| u64::try_from(s).ok())
        .ok_or_else(|| Error::InvalidPdf("the trailer has no /Size".into()))?;
    let field_num = sig_num + 1;
    let (sig_id, field_id) = match (u32::try_from(sig_num), u32::try_from(field_num)) {
        (Ok(s), Ok(f)) => (s, f),
        _ => {
            return Err(Error::InvalidPdf(format!(
                "trailer /Size {sig_num} leaves no object number for the signature"
            )))
        },
    };

    let plan = resolve_plan(&doc)?;
    let dict_text = build_dict(sig_num, &plan)?;
    let contents_in_dict = find_contents_offset_in_text(dict_text.as_bytes())
        .ok_or_else(|| Error::InvalidPdf("cannot find /Contents in built sig dict".into()))?;

    let serializer = crate::writer::ObjectSerializer::new();
    let others: Vec<(crate::object::ObjectRef, Vec<u8>)> =
        signature_field_objects(&doc, sig_id, field_id, &plan)?
            .into_iter()
            .map(|(r, obj)| Ok((r, serializer.try_serialize_indirect(r.id, r.gen, &obj)?)))
            .collect::<Result<_>>()?;

    let sig_dict_start = pdf_data.len();
    let mut entries: Vec<(u32, u16, usize)> = vec![(sig_id, 0, sig_dict_start)];
    let mut at = sig_dict_start + dict_text.len();
    for (r, bytes) in &others {
        entries.push((r.id, r.gen, at));
        at += bytes.len();
    }
    let xref_start = at;
    entries.sort_by_key(|&(id, ..)| id);
    let mut xref_section = String::from("xref\n");
    for (id, gen, offset) in &entries {
        xref_section.push_str(&format!("{id} 1\n{offset:010} {gen:05} n \r\n"));
    }

    let trailer_section = format!(
        "trailer\n<< /Size {} /Prev {}{} >>\n",
        field_num + 1,
        prev_startxref,
        super::incremental::carried_trailer_entries(&doc)?,
    );
    let startxref_section = format!("startxref\n{}\n%%EOF\n", xref_start);

    let total_len =
        xref_start + xref_section.len() + trailer_section.len() + startxref_section.len();
    let contents_abs = sig_dict_start + contents_in_dict;
    let after_contents = contents_abs + contents_size;
    let byte_range: [i64; 4] = [
        0,
        contents_abs as i64,
        after_contents as i64,
        (total_len - after_contents) as i64,
    ];

    let mut output = Vec::with_capacity(total_len);
    output.extend_from_slice(pdf_data);
    output.extend_from_slice(patch_byterange(dict_text, &byte_range).as_bytes());
    for (_, bytes) in &others {
        output.extend_from_slice(bytes);
    }
    output.extend_from_slice(xref_section.as_bytes());
    output.extend_from_slice(trailer_section.as_bytes());
    output.extend_from_slice(startxref_section.as_bytes());
    debug_assert_eq!(output.len(), total_len, "assembled length mismatch");

    Ok(SignatureUpdate {
        output,
        contents_abs,
        byte_range,
    })
}

/// The objects that make signature dictionary `sig_id` a signature a reader
/// finds, as `(reference, object)` pairs to write in the update:
///
/// - the signature field `field_id`, merged with its widget annotation as
///   §12.7.3.1 allows for a field with one widget, `/FT /Sig`, `/V` the
///   signature, and an empty `/Rect` on the first page — §12.7.4.5:
///   "Signature fields that are not intended to be visible shall have an
///   annotation rectangle that has zero height and width.";
/// - the interactive form, with the field appended to `/Fields` and `SigFlags`
///   bits 1 and 2 set, SignaturesExist and AppendOnly (§12.7.2, Table 219);
/// - the first page, with the widget appended to `/Annots`.
///
/// Whichever of the form, its `/Fields` array, the page and its `/Annots`
/// array is an indirect object is rewritten in place under its own
/// reference; a direct one is rewritten with the object that holds it.
///
/// An encrypted document is refused: the rewritten catalog and page would be
/// written with their strings in clear text, which §7.6.1 does not allow.
fn signature_field_objects(
    doc: &crate::document::PdfDocument,
    sig_id: u32,
    field_id: u32,
    plan: &SignPlan,
) -> Result<Vec<(crate::object::ObjectRef, crate::object::Object)>> {
    use crate::object::{Object, ObjectRef};
    use std::collections::HashMap;

    if doc.is_encrypted() {
        return Err(Error::Unsupported(
            "signing an encrypted document from its bytes: the signature field, form and page \
             would be written unencrypted"
                .into(),
        ));
    }
    let root_ref = doc
        .trailer()
        .as_dict()
        .and_then(|t| t.get("Root"))
        .and_then(Object::as_reference)
        .ok_or_else(|| Error::InvalidPdf("trailer /Root is not a reference".into()))?;
    let dict_of = |obj: Object, what: &str| -> Result<HashMap<String, Object>> {
        match obj {
            Object::Dictionary(d) => Ok(d),
            _ => Err(Error::InvalidPdf(format!("{what} is not a dictionary"))),
        }
    };
    let array_of = |obj: Object, what: &str| -> Result<Vec<Object>> {
        match obj {
            Object::Array(a) => Ok(a),
            _ => Err(Error::InvalidPdf(format!("{what} is not an array"))),
        }
    };

    let mut out: Vec<(ObjectRef, Object)> = Vec::new();
    let mut catalog = dict_of(doc.load_object(root_ref)?, "the catalog")?;
    // A new field goes on the first page; an existing one is already placed.
    let new_field = plan.field.is_none();
    let page_ref = if new_field {
        doc.get_page_ref(0)?
    } else {
        ObjectRef::new(0, 0)
    };
    let mut page = if new_field {
        dict_of(doc.load_object(page_ref)?, "the first page")?
    } else {
        HashMap::new()
    };
    let field_ref = ObjectRef::new(field_id, 0);
    let mut catalog_changed = false;

    // The interactive form, wherever it lives.
    let form_ref = match catalog.get("AcroForm") {
        Some(Object::Reference(r)) => Some(*r),
        _ => None,
    };
    let mut form = match catalog.get("AcroForm").cloned() {
        Some(Object::Reference(r)) => dict_of(doc.load_object(r)?, "/AcroForm")?,
        Some(other @ Object::Dictionary(_)) => dict_of(other, "/AcroForm")?,
        None => HashMap::new(),
        Some(_) => return Err(Error::InvalidPdf("/AcroForm is not a dictionary".into())),
    };

    // Its fields.
    let fields_ref = match form.get("Fields") {
        Some(Object::Reference(r)) => Some(*r),
        _ => None,
    };
    let mut fields = match form.get("Fields").cloned() {
        Some(Object::Reference(r)) => array_of(doc.load_object(r)?, "/Fields")?,
        Some(other) => array_of(other, "/Fields")?,
        None => Vec::new(),
    };

    if let Some(existing) = &plan.field {
        // §12.7.4.5: signing an existing field fills in its /V.
        let mut filled = existing.dict.clone();
        filled.insert("V".to_string(), Object::Reference(ObjectRef::new(sig_id, 0)));
        out.push((existing.reference, Object::Dictionary(filled)));
    } else {
        let name = free_signature_name(doc, &fields)?;
        out.push((
            field_ref,
            Object::Dictionary(HashMap::from([
                ("Type".to_string(), Object::Name("Annot".into())),
                ("Subtype".to_string(), Object::Name("Widget".into())),
                ("FT".to_string(), Object::Name("Sig".into())),
                ("T".to_string(), Object::String(name.into_bytes())),
                ("V".to_string(), Object::Reference(ObjectRef::new(sig_id, 0))),
                ("Rect".to_string(), Object::Array(vec![Object::Integer(0); 4])),
                // Print (bit 3) and Locked (bit 8), §12.5.3 Table 165.
                ("F".to_string(), Object::Integer(132)),
                ("P".to_string(), Object::Reference(page_ref)),
            ])),
        ));

        fields.push(Object::Reference(field_ref));
        match fields_ref {
            Some(r) => out.push((r, Object::Array(fields))),
            None => {
                form.insert("Fields".into(), Object::Array(fields));
            },
        }
    }
    let flags = form
        .get("SigFlags")
        .and_then(Object::as_integer)
        .unwrap_or(0);
    form.insert("SigFlags".into(), Object::Integer(flags | 3));
    match form_ref {
        Some(r) => out.push((r, Object::Dictionary(form))),
        None => {
            catalog.insert("AcroForm".into(), Object::Dictionary(form));
            catalog_changed = true;
        },
    }

    // §12.8.4 Table 22: the catalog's /Perms /DocMDP names the certification
    // signature. An existing permissions dictionary (usage rights, say) keeps
    // its other entries.
    if plan.certification.is_some() {
        let docmdp = Object::Reference(ObjectRef::new(sig_id, 0));
        match catalog.get("Perms").cloned() {
            Some(Object::Reference(r)) => {
                let mut perms = dict_of(doc.load_object(r)?, "/Perms")?;
                perms.insert("DocMDP".into(), docmdp);
                out.push((r, Object::Dictionary(perms)));
            },
            other => {
                let mut perms = match other {
                    Some(p) => dict_of(p, "/Perms")?,
                    None => HashMap::new(),
                };
                perms.insert("DocMDP".into(), docmdp);
                catalog.insert("Perms".into(), Object::Dictionary(perms));
                catalog_changed = true;
            },
        }
    }
    if catalog_changed {
        out.push((root_ref, Object::Dictionary(catalog)));
    }
    if !new_field {
        return Ok(out);
    }

    // The page that carries the widget.
    match page.get("Annots").cloned() {
        Some(Object::Reference(r)) => {
            let mut annots = array_of(doc.load_object(r)?, "/Annots")?;
            annots.push(Object::Reference(field_ref));
            out.push((r, Object::Array(annots)));
        },
        other => {
            let mut annots = match other {
                Some(a) => array_of(a, "/Annots")?,
                None => Vec::new(),
            };
            annots.push(Object::Reference(field_ref));
            page.insert("Annots".into(), Object::Array(annots));
            out.push((page_ref, Object::Dictionary(page)));
        },
    }
    Ok(out)
}

/// The first of `Signature1`, `Signature2`, … that no field of `fields`, the
/// form's top level, has: a field's fully qualified name is its own
/// (ISO 32000-1:2008 §12.7.3.2).
fn free_signature_name(
    doc: &crate::document::PdfDocument,
    fields: &[crate::object::Object],
) -> Result<String> {
    const STEM: &str = "Signature";
    let mut taken = std::collections::HashSet::new();
    for field in fields {
        // A field that cannot be read has no name a reader could show.
        let Ok(field) = doc.resolve_shared(field) else {
            continue;
        };
        let name = field
            .as_dict()
            .and_then(|d| d.get("T"))
            .and_then(|name| doc.resolve_shared(name).ok());
        let name = name
            .as_ref()
            .and_then(|name| name.as_string())
            .map(crate::text_string::decode_text_string);
        if let Some(name) = name.filter(|name| name.starts_with(STEM)) {
            taken.insert(name);
        }
    }
    (1u32..=u32::MAX)
        .map(|n| format!("{STEM}{n}"))
        .find(|name| !taken.contains(name))
        .ok_or_else(|| Error::InvalidPdf("no free signature field name".into()))
}

/// Patch the `0000000000 0000000000 0000000000 0000000000` placeholder in the
/// signature dict text with the actual ByteRange values. The output is always
/// the same length as the input because each field is right-justified in a
/// `BR_FIELD_W`-wide space (trailing spaces absorb the freed digits).
fn patch_byterange(mut text: String, br: &[i64; 4]) -> String {
    // Re-format each number right-justified in BR_FIELD_W characters.
    // The placeholder "0000000000" is replaced by e.g. "         0" or "1234567890".
    let replacement = format!(
        "{:>BR_FIELD_W$} {:>BR_FIELD_W$} {:>BR_FIELD_W$} {:>BR_FIELD_W$}",
        br[0], br[1], br[2], br[3],
    );
    assert_eq!(
        replacement.len(),
        BR_PLACEHOLDER.len(),
        "replacement must have the same length as the placeholder"
    );
    if let Some(pos) = text.find(BR_PLACEHOLDER) {
        text.replace_range(pos..pos + BR_PLACEHOLDER.len(), &replacement);
    }
    text
}

/// Find the byte offset of the `<` that opens `/Contents <...>` within `data`.
/// Matches the first `<` that follows a `/Contents` keyword (skipping optional
/// whitespace).
fn find_contents_offset_in_text(data: &[u8]) -> Option<usize> {
    let pattern = b"/Contents ";
    let pos = data.windows(pattern.len()).position(|w| w == pattern)?;
    let after = pos + pattern.len();
    // Skip additional whitespace before '<'
    for (i, &b) in data[after..].iter().enumerate() {
        if b == b'<' {
            return Some(after + i);
        }
        if b != b' ' && b != b'\t' && b != b'\r' && b != b'\n' {
            break;
        }
    }
    None
}

// ─── PDF string helper ───────────────────────────────────────────────────────

/// The date of a document timestamp: the clock, which a timestamp token
/// attests to anyway.
fn format_pdf_date() -> String {
    crate::pdf_date::format_pdf_date_utc()
}

// ─── Tests ───────────────────────────────────────────────────────────────────

/// Parse the total byte length of a DER SEQUENCE from its hex encoding.
/// Handles the definite long form (0x82 two-byte length) used by CMS blobs.
#[cfg(test)]
fn der_sequence_len_from_hex(hex: &str) -> usize {
    let lb = u8::from_str_radix(&hex[2..4], 16).expect("DER len byte");
    if lb < 0x80 {
        (lb as usize) + 2
    } else {
        let n = (lb & 0x7f) as usize;
        let mut len = 0usize;
        for i in 0..n {
            let b = u8::from_str_radix(&hex[(4 + i * 2)..(6 + i * 2)], 16).expect("DER len");
            len = (len << 8) | (b as usize);
        }
        len + 2 + n
    }
}

#[cfg(test)]
#[path = "_tests/sign_bytes__tests.rs"]
mod tests;
