//! PDF §7.6.3.2 `/P` permission flag set.
//!
//! `PdfDocument::permissions()` returns this struct when the document
//! is encrypted. Per PDF spec §7.6.3.2 Table 22:
//!
//! | Bit | Meaning |
//! |---|---|
//! | 3 | print (low resolution) |
//! | 4 | modify (other than annotation / form fill) |
//! | 5 | copy text and graphics |
//! | 6 | annotate and form-fill |
//! | 9 | fill forms (rev ≥ 3) |
//! | 10 | accessibility extract (rev ≥ 3) |
//! | 11 | assemble (rev ≥ 3) |
//! | 12 | print high resolution (rev ≥ 3) |
//!
//! Per PDF spec language, `/P` permissions are **advisory** — readers
//! shall not enforce them. pdf_oxide surfaces them so callers who want
//! to enforce can do so themselves.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

/// Decoded `/P` permission flags from a PDF's standard encryption
/// dictionary (§7.6.3.2 Table 22).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfPermissions {
    /// Bit 3: print (low resolution).
    pub print_low_res: bool,
    /// Bit 4: modify (other than annotation / form fill).
    pub modify: bool,
    /// Bit 5: copy text and graphics.
    pub copy: bool,
    /// Bit 6: annotate and form-fill.
    pub annotate: bool,
    /// Bit 9 (rev ≥ 3): fill interactive form fields.
    pub fill_forms: bool,
    /// Bit 10 (rev ≥ 3): extract for accessibility.
    pub accessibility: bool,
    /// Bit 11 (rev ≥ 3): assemble (insert/rotate/delete pages).
    pub assemble: bool,
    /// Bit 12 (rev ≥ 3): print high resolution.
    pub print_high_res: bool,
    /// Raw `/P` integer for callers that need the pre-decoded value.
    /// PDF uses two's-complement int32 with bits 13–32 reserved.
    pub raw_p: i32,
}

impl PdfPermissions {
    /// Decode a `/P` flag integer per spec §7.6.3.2 Table 22.
    ///
    /// Note: bit positions in the spec are 1-indexed; this code uses
    /// 0-indexed shifts. So "bit 3" in spec = shift `1 << 2` here.
    pub fn from_p_flag(p: i32) -> Self {
        Self {
            print_low_res: (p & (1 << 2)) != 0,
            modify: (p & (1 << 3)) != 0,
            copy: (p & (1 << 4)) != 0,
            annotate: (p & (1 << 5)) != 0,
            fill_forms: (p & (1 << 8)) != 0,
            accessibility: (p & (1 << 9)) != 0,
            assemble: (p & (1 << 10)) != 0,
            print_high_res: (p & (1 << 11)) != 0,
            raw_p: p,
        }
    }

    /// Decode `/P` as the security handler's revision `r` defines it.
    ///
    /// Revision 2 defines only bits 3–6, and applications "shall ignore all
    /// flags other than those" (Adobe errata to Table 22): there, bit 6 also
    /// governs form filling, bit 5 extraction for accessibility, bit 4
    /// assembly, and bit 3 printing at full quality. Revisions 3 and later
    /// define bits 9–12 in their own right.
    pub fn from_p_flag_for_revision(p: i32, r: u32) -> Self {
        let mut perms = Self::from_p_flag(p);
        if r <= 2 {
            perms.fill_forms = perms.annotate;
            perms.accessibility = perms.copy;
            perms.assemble = perms.modify;
            perms.print_high_res = perms.print_low_res;
        }
        perms
    }

    /// "All allowed" — convenience for the no-restrictions case where
    /// `/P = -1` (every bit set; common for unencrypted-but-tagged
    /// documents).
    pub fn all_allowed() -> Self {
        Self::from_p_flag(-1)
    }
}

#[cfg(test)]
#[path = "_tests/permissions__tests.rs"]
mod tests;
