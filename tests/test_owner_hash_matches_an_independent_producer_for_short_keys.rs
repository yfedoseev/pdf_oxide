//! Revision-3 owner-password entries made with keys shorter than 128 bits.
//!
//! ISO 32000-1:2008 §7.6.3.4 words the 50 extra MD5 rounds of Algorithms 2
//! and 3 differently, and the two readings disagree when the key is shorter
//! than 16 bytes. The values below were produced by an independent
//! implementation (owner password `ownerpw`, user password `userpw`,
//! revision 3) and are accepted by every mainstream
//! reader; this library must reproduce and accept them. The key length is part
//! of each vector.
#![cfg(legacy_crypto)]

use pdf_oxide::encryption::{compute_owner_password_hash, EncryptionHandler};
use pdf_oxide::object::Object;
use std::collections::HashMap;

struct Vector {
    key_bits: i64,
    id: &'static str,
    o: &'static str,
    u: &'static str,
}

const VECTORS: [Vector; 2] = [
    Vector {
        key_bits: 40,
        id: "4AACB190B5452CAC302B489DB29C3568",
        o: "68dbca4666a2877bc572da0efdc5103d708a525de32c51996040a12d589ac0db",
        u: "3845ccde65d772b438d808f21329e50b28bf4e5e4e758a4164004e56fffa0108",
    },
    Vector {
        key_bits: 80,
        id: "DDCA73EB5E9627AA245694C790CD2FA4",
        o: "4880a7aedbf72ef18cb44edd71c583291ee4d5b1c03cffe01a8f0ae7189461d7",
        u: "336783e182c1badeb0b0c8d689425fd428bf4e5e4e758a4164004e56fffa0108",
    },
];

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn encrypt_dict(v: &Vector) -> Object {
    let mut d = HashMap::new();
    d.insert("Filter".to_string(), Object::Name("Standard".into()));
    d.insert("V".to_string(), Object::Integer(2));
    d.insert("R".to_string(), Object::Integer(3));
    d.insert("Length".to_string(), Object::Integer(v.key_bits));
    d.insert("O".to_string(), Object::String(unhex(v.o)));
    d.insert("U".to_string(), Object::String(unhex(v.u)));
    d.insert("P".to_string(), Object::Integer(-4));
    Object::Dictionary(d)
}

#[test]
fn test_owner_entry_for_a_short_key_equals_the_independent_producers() {
    for v in &VECTORS {
        let computed =
            compute_owner_password_hash(b"ownerpw", b"userpw", 3, (v.key_bits / 8) as usize)
                .expect("compute /O");
        assert_eq!(computed, unhex(v.o), "/O for a {}-bit key", v.key_bits);
    }
}

#[test]
fn test_owner_password_opens_a_short_key_document_from_another_producer() {
    for v in &VECTORS {
        let obj = encrypt_dict(v);
        let mut as_owner = EncryptionHandler::new(&obj, unhex(v.id)).expect("handler");
        assert!(
            as_owner.authenticate(b"ownerpw").expect("auth"),
            "owner password, {}-bit key",
            v.key_bits
        );
        let mut as_user = EncryptionHandler::new(&obj, unhex(v.id)).expect("handler");
        assert!(as_user.authenticate(b"userpw").expect("auth"), "user password");
        let mut wrong = EncryptionHandler::new(&obj, unhex(v.id)).expect("handler");
        assert!(!wrong.authenticate(b"not-a-password").expect("auth"));
    }
}
