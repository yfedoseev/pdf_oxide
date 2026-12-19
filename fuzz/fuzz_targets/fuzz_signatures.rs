#![no_main]

mod provider;

use libfuzzer_sys::fuzz_target;
use pdf_oxide::signatures::{
    enumerate_signatures, extract_signer_certificate_der, verify_signer, verify_signer_detached,
    ByteRangeCalculator, Timestamp,
};
use pdf_oxide::PdfDocument;

// The signature parsers consume a signature dictionary's `/Contents` — bytes
// the document's author chose freely: BER that is normalised to DER, a CMS
// SignedData, the signer's certificate, an RFC 3161 timestamp token, and the
// `/ByteRange` that selects which file bytes were signed. None of it is
// reached by the parse or render targets, because `signatures` is not a
// default feature.
//
// The input is used both ways: as raw `/Contents` bytes for the CMS,
// certificate and timestamp parsers, and as a whole PDF whose signature
// fields are enumerated and whose byte ranges are walked. The contract is the
// same as the other targets': no input may panic, overflow or hang, and the
// same bytes must give the same answer on a second call.
fuzz_target!(init: provider::install(), |data: &[u8]| {
    twice("verify_signer", || verify_signer(data));
    twice("verify_signer_detached", || verify_signer_detached(data, b"signed content"));
    twice("extract_signer_certificate_der", || extract_signer_certificate_der(data));
    twice("Timestamp::from_der", || {
        Timestamp::from_der(data).map(|timestamp| {
            let verified = timestamp.verify();
            (timestamp, verified)
        })
    });

    // A byte range read from the input itself, so offsets and lengths take
    // hostile values, including negative and overflowing ones.
    if data.len() >= 32 {
        let field = |i: usize| i64::from_le_bytes(data[i * 8..i * 8 + 8].try_into().unwrap());
        let byte_range = [field(0), field(1), field(2), field(3)];
        twice("validate_byte_range", || {
            ByteRangeCalculator::validate_byte_range(&byte_range, data.len())
        });
        twice("extract_signed_bytes", || {
            ByteRangeCalculator::extract_signed_bytes(data, &byte_range)
        });
    }
    twice("find_contents_offset", || ByteRangeCalculator::find_contents_offset(data, 0));

    if let Ok(doc) = PdfDocument::from_bytes(data.to_vec()) {
        twice("enumerate_signatures", || enumerate_signatures(&doc));
    }
});

/// A second oracle beside the panic one: each parser, given the same bytes
/// twice, must give the same answer twice — the same value, or the same
/// error. A panic-only oracle passes a parser whose answer depends on
/// iteration order, on what an earlier call cached, or on uninitialised
/// memory; comparing two calls sees all three. The answers are compared by
/// their `Debug` form, which every result type here has and which spells
/// out an error's message.
fn twice<T: std::fmt::Debug>(what: &str, call: impl Fn() -> T) {
    let first = format!("{:?}", call());
    let second = format!("{:?}", call());
    assert!(
        first == second,
        "{what} answered the same bytes differently twice:\n{first}\n{second}"
    );
}
