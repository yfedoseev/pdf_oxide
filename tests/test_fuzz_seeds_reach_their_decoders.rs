//! The committed fuzz seeds reach the code their names promise.
//!
//! A seed is only useful to the fuzzer if it starts a run inside the code it
//! was written for: an image seed must get its bitstream into the decoder for
//! its filter, an encrypted seed must get through the security handler and
//! decrypt. A seed that is rejected one step earlier (a wrong length, a bad
//! key derivation) still opens, still parses and still makes every target
//! return without a panic, so nothing else would notice. Each test here
//! decodes a seed through the path it names and checks what comes out.
//!
//! The seeds are written by `tools/gen_fuzz_seeds.py`.

use pdf_oxide::PdfDocument;

fn seed(name: &str) -> PdfDocument {
    let path = format!("{}/fuzz/seeds/{name}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    PdfDocument::from_bytes(bytes).unwrap_or_else(|e| panic!("{name} opens: {e}"))
}

#[cfg(feature = "rendering")]
mod images {
    use super::seed;
    use pdf_oxide::rendering::{render_page, RenderOptions};

    /// The grey level at a point given in PDF user space, on a page rendered
    /// at 72 dpi (one pixel per point, origin at the top left).
    fn grey_at(name: &str, x: u32, y: u32) -> u8 {
        let doc = seed(name);
        let page = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw())
            .unwrap_or_else(|e| panic!("{name} renders: {e}"));
        let row = page.height - 1 - y;
        let at = ((row * page.width + x) * 4) as usize;
        let [r, g, b] = [page.data[at], page.data[at + 1], page.data[at + 2]];
        assert!(r == g && g == b, "{name}: ({x}, {y}) is not grey: {r} {g} {b}");
        r
    }

    /// The bi-level seeds draw an 8 x 8 picture whose rows are two white
    /// pixels, four black, two white, into a 100-point square at `left`.
    fn assert_bars(name: &str, left: u32) {
        let row = 150;
        assert_eq!(grey_at(name, left + 12, row), 255, "{name}: column 0 is white");
        assert_eq!(grey_at(name, left + 37, row), 0, "{name}: column 2 is black");
        assert_eq!(grey_at(name, left + 62, row), 0, "{name}: column 5 is black");
        assert_eq!(grey_at(name, left + 88, row), 255, "{name}: column 7 is white");
    }

    #[test]
    fn test_ccitt_seed_decodes_a_group_4_and_a_group_3_image() {
        assert_bars("ccitt_group4_and_group3_images.pdf", 50);
        assert_bars("ccitt_group4_and_group3_images.pdf", 200);
    }

    #[test]
    fn test_jbig2_seed_decodes_an_mmr_region_through_the_jbig2_decoder() {
        assert_bars("jbig2_mmr_and_arithmetic_images.pdf", 50);
    }

    #[test]
    fn test_jbig2_seed_decodes_an_arithmetic_coded_region() {
        // The payload is arbitrary bytes, so the picture is whatever the
        // arithmetic decoder makes of them; what is checked is that a
        // picture was painted at all. A rejected stream paints nothing,
        // leaving the square the page's white.
        let name = "jbig2_mmr_and_arithmetic_images.pdf";
        let painted = (0..8)
            .flat_map(|row| (0..8).map(move |col| (200 + 12 + col * 25, 100 + 6 + row * 12)))
            .any(|(x, y)| grey_at(name, x, y) == 0);
        assert!(painted, "{name}: the arithmetic-coded region painted no black pixel");
    }

    #[test]
    fn test_dct_seed_decodes_to_its_single_dc_grey() {
        let grey = grey_at("dct_image.pdf", 100, 150);
        assert!(grey.abs_diff(136) <= 1, "dct_image.pdf: grey {grey}, expected 136");
    }

    #[test]
    fn test_jpx_seed_decodes_to_the_mid_grey_of_an_empty_packet() {
        let grey = grey_at("jpx_image.pdf", 100, 150);
        assert!(grey.abs_diff(128) <= 1, "jpx_image.pdf: grey {grey}, expected 128");
    }
}

mod encryption {
    use super::seed;

    /// Opens without a password, decrypts its content stream and its
    /// `/Info` string, and takes the owner password but not another one.
    fn assert_decrypts(name: &str) {
        let doc = seed(name);
        assert!(doc.is_encrypted(), "{name} is encrypted");
        let text = doc
            .extract_text(0)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(text.contains("Encrypted text."), "{name}: content stream read {text:?}");
        let info = doc
            .document_info()
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(info.title.as_deref(), Some("Encrypted title"), "{name}: /Info /Title");
        assert!(doc.authenticate(b"owner").expect("authenticates"), "{name}: owner password");
        assert!(
            !doc.authenticate(b"not the password")
                .expect("authenticates"),
            "{name}"
        );
    }

    #[cfg(all(feature = "legacy-crypto", not(feature = "fips")))]
    #[test]
    fn test_rc4_40_bit_seed_decrypts_with_the_empty_user_password() {
        assert_decrypts("encrypted_rc4_40_r2.pdf");
    }

    #[cfg(all(feature = "legacy-crypto", not(feature = "fips")))]
    #[test]
    fn test_rc4_128_bit_seed_decrypts_with_the_empty_user_password() {
        assert_decrypts("encrypted_rc4_128_r3.pdf");
    }

    #[cfg(all(feature = "legacy-crypto", not(feature = "fips")))]
    #[test]
    fn test_aesv2_seed_decrypts_with_the_empty_user_password() {
        assert_decrypts("encrypted_aesv2_r4.pdf");
    }

    #[test]
    fn test_aesv3_seed_decrypts_with_the_empty_user_password() {
        assert_decrypts("encrypted_aesv3_r6.pdf");
    }
}
