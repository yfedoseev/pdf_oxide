#![no_main]

mod provider;

use std::collections::HashMap;

use libfuzzer_sys::fuzz_target;
use pdf_oxide::encryption::EncryptionHandler;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

// The standard security handler, from fuzzed passwords and fuzzed
// encryption dictionaries.
//
// No other target hands the password check anything but the empty password
// the reader tries on open, so SASLprep (RFC 4013, applied to R5 and R6
// passwords) and the R6 hash (ISO 32000-2 Algorithm 2.B) never see a hostile
// string; and the parse targets reach `EncryptionHandler::new` only when a
// mutation keeps a trailer, an `/Encrypt` dictionary and a file ID coherent.
// The first byte picks the mode:
//
// - even: the rest of the input is a password, tried against one of the
//   committed encrypted seeds (R2, R3, R4, R6, by the byte's upper bits).
//   Each seed's user password is empty and its owner password is `owner`, so
//   those two must authenticate and the answer for any other password must be
//   the same on a second try.
// - odd: the input builds the encryption dictionary itself — `/V`, `/R`,
//   `/Length`, `/P`, the crypt filter method and the `/O`, `/U`, `/OE`, `/UE`
//   and `/Perms` strings at fuzzed lengths — and the rest is a password. When
//   the password authenticates, the remaining bytes are decrypted as a stream
//   and as a string.
fuzz_target!(init: provider::install(), |data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    if mode & 1 == 0 {
        password_against_seed(usize::from(mode >> 1) % SEEDS.len(), rest);
    } else {
        hostile_dictionary(rest);
    }
});

const SEEDS: [&[u8]; 4] = [
    include_bytes!("../seeds/encrypted_rc4_40_r2.pdf"),
    include_bytes!("../seeds/encrypted_rc4_128_r3.pdf"),
    include_bytes!("../seeds/encrypted_aesv2_r4.pdf"),
    include_bytes!("../seeds/encrypted_aesv3_r6.pdf"),
];

fn password_against_seed(seed: usize, password: &[u8]) {
    // A build without the legacy algorithms refuses R2-R4 with an error, on
    // open or on authentication; it must still read R6.
    let refused = cfg!(feature = "fips") && seed < 3;
    let doc = match PdfDocument::from_bytes(SEEDS[seed].to_vec()) {
        Ok(doc) => doc,
        Err(e) => {
            assert!(refused, "encrypted seed {seed} does not open: {e}");
            return;
        },
    };
    let first = doc.authenticate(password);
    let second = doc.authenticate(password);
    assert_eq!(
        format!("{first:?}"),
        format!("{second:?}"),
        "the same password was answered differently twice"
    );
    if !refused && (password.is_empty() || password == b"owner") {
        assert!(
            matches!(first, Ok(true)),
            "seed {seed} refused its own password {password:?}: {first:?}"
        );
    }
    if let Ok(true) = first {
        let _ = doc.extract_text(0);
    }
}

fn hostile_dictionary(data: &[u8]) {
    let mut input = Input(data);
    let (Some(v), Some(r), Some(length), Some(p), Some(method)) =
        (input.byte(), input.byte(), input.byte(), input.byte(), input.byte())
    else {
        return;
    };

    let mut dict = HashMap::new();
    dict.insert("Filter".to_string(), Object::Name("Standard".to_string()));
    dict.insert("V".to_string(), Object::Integer(i64::from(v % 7)));
    dict.insert("R".to_string(), Object::Integer(i64::from(r % 8)));
    dict.insert("Length".to_string(), Object::Integer(i64::from(length) * 8));
    dict.insert("P".to_string(), Object::Integer(-i64::from(p) - 1));
    for key in ["O", "U", "OE", "UE", "Perms"] {
        if let Some(value) = input.string() {
            dict.insert(key.to_string(), Object::String(value.to_vec()));
        }
    }
    let cfm = ["None", "V2", "AESV2", "AESV3", "Unknown"][usize::from(method % 5)];
    let mut filter = HashMap::new();
    filter.insert("CFM".to_string(), Object::Name(cfm.to_string()));
    filter.insert("Length".to_string(), Object::Integer(i64::from(length)));
    let mut filters = HashMap::new();
    filters.insert("StdCF".to_string(), Object::Dictionary(filter));
    dict.insert("CF".to_string(), Object::Dictionary(filters));
    dict.insert("StmF".to_string(), Object::Name("StdCF".to_string()));
    dict.insert("StrF".to_string(), Object::Name("StdCF".to_string()));
    dict.insert("EncryptMetadata".to_string(), Object::Boolean(method & 0x80 == 0));

    let file_id = input.string().unwrap_or_default().to_vec();
    let password = input.string().unwrap_or_default();
    let ciphertext = input.0;

    let Ok(mut handler) = EncryptionHandler::new(&Object::Dictionary(dict), file_id) else {
        return;
    };
    if let Ok(true) = handler.authenticate(password) {
        let _ = handler.decrypt_stream(ciphertext, 1, 0);
        let _ = handler.decrypt_string(ciphertext, 1, 0);
    }
}

/// The input read front to back: single bytes, and strings as a length byte
/// followed by that many bytes (fewer at the end of the input).
struct Input<'a>(&'a [u8]);

impl<'a> Input<'a> {
    fn byte(&mut self) -> Option<u8> {
        let (&first, rest) = self.0.split_first()?;
        self.0 = rest;
        Some(first)
    }

    fn string(&mut self) -> Option<&'a [u8]> {
        let length = usize::from(self.byte()?).min(self.0.len());
        let (value, rest) = self.0.split_at(length);
        self.0 = rest;
        Some(value)
    }
}
