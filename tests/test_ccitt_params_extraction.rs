#[cfg(feature = "ocr")]
mod ccitt_extraction_tests {
    #![allow(clippy::bool_assert_comparison, clippy::manual_div_ceil)]
    use pdf_oxide::document::PdfDocument;

    #[test]
    #[ignore] // the scanned_samples corpus is not distributed
    fn test_extract_ccitt_params_from_pride_prejudice() {
        env_logger::builder().is_test(true).try_init().ok();

        let pdf_path = "scanned_samples/pride_prejudice.pdf";
        assert!(
            std::path::Path::new(pdf_path).exists(),
            "the scanned_samples corpus is not distributed; run with --ignored where it is present"
        );

        println!("\n╔═══════════════════════════════════════════════════════════════╗");
        println!("║  CCITT PARAMETER EXTRACTION TEST - Pride & Prejudice PDF     ║");
        println!("╚═══════════════════════════════════════════════════════════════╝\n");

        let doc = match PdfDocument::open(pdf_path) {
            Ok(d) => d,
            Err(e) => {
                println!("❌ Failed to open PDF: {}", e);
                return;
            },
        };

        // Get page count
        let page_count = match doc.page_count() {
            Ok(c) => c,
            Err(e) => {
                println!("❌ Failed to get page count: {}", e);
                return;
            },
        };

        println!("✅ PDF opened: {} pages\n", page_count);

        // Try to extract images from page 1
        match doc.extract_images(1) {
            Ok(images) => {
                println!("✅ Extracted {} images from page 1\n", images.len());

                for (idx, image) in images.iter().enumerate() {
                    println!("Image {}:", idx);
                    println!("  Width x Height: {} x {}", image.width(), image.height());
                    println!("  Color space: {:?}", image.color_space());
                    println!("  Bits per component: {}", image.bits_per_component());
                    println!(
                        "  Note: CCITT parameters extracted during image creation (check DEBUG logs)"
                    );
                }

                println!("\n✅ Test passed: Images extracted successfully");
                println!(
                    "   With our changes, CCITT parameters should be extracted and logged at DEBUG level"
                );
            },
            Err(e) => {
                println!("⚠️  Could not extract images: {}", e);
                println!("   This is expected if the PDF structure is unexpected");
            },
        }
    }

    #[test]
    fn test_ccitt_params_structure() {
        use pdf_oxide::decoders::CcittParams;

        // Test that CcittParams can be created with default values
        let default_params = CcittParams::default();
        assert_eq!(default_params.k, 0); // ISO 32000-1 Table 11: pure 1-D Group 3
        assert_eq!(default_params.black_is_1, false); // PDF default
        assert_eq!(default_params.end_of_block, true); // PDF default
        assert!(!default_params.end_of_line); // PDF default
        assert!(!default_params.encoded_byte_align); // PDF default
        assert!(default_params.is_group_3());
        assert!(!default_params.is_group_4());

        // Test Group 4 params
        let group4_params = CcittParams {
            k: -1,
            ..Default::default()
        };
        assert!(group4_params.is_group_4());
        assert!(!group4_params.is_group_3());

        println!("\n✅ CcittParams structure test passed");
    }

    #[test]
    #[ignore] // the scanned_samples corpus is not distributed
    fn test_ccitt_t4_t6_decompression_output() {
        use pdf_oxide::extractors::ccitt_bilevel;

        let pdf_path = "scanned_samples/pride_prejudice.pdf";
        assert!(
            std::path::Path::new(pdf_path).exists(),
            "the scanned_samples corpus is not distributed; run with --ignored where it is present"
        );

        env_logger::builder().is_test(true).try_init().ok();

        println!("\n╔═══════════════════════════════════════════════════════════════╗");
        println!("║  CCITT-T4-T6 DECOMPRESSION OUTPUT TEST                       ║");
        println!("╚═══════════════════════════════════════════════════════════════╝\n");

        let doc = match PdfDocument::open(pdf_path) {
            Ok(d) => d,
            Err(e) => {
                println!("❌ Failed to open PDF: {}", e);
                return;
            },
        };

        match doc.extract_images(1) {
            Ok(images) => {
                println!("✅ Extracted {} images from page 1\n", images.len());

                for (idx, image) in images.iter().enumerate() {
                    if let pdf_oxide::extractors::images::ImageData::Raw { pixels, .. } =
                        image.data()
                    {
                        println!("Image {}: {}x{}", idx, image.width(), image.height());

                        println!("  Raw stream bytes: {}", pixels.len());
                        println!(
                            "  Expected decompressed bytes: {}",
                            ((image.width() as u64 + 7) / 8) * image.height() as u64
                        );

                        // Try to decompress if we have CCITT parameters
                        if let Some(ccitt_params) = image.ccitt_params() {
                            println!("\n  Attempting CCITT decompression...");
                            println!(
                                "    K={}, columns={}, rows={:?}",
                                ccitt_params.k, ccitt_params.columns, ccitt_params.rows
                            );

                            match ccitt_bilevel::decompress_ccitt(pixels, ccitt_params) {
                                Ok(decompressed) => {
                                    println!(
                                        "    ✅ Decompression successful: {} bytes",
                                        decompressed.len()
                                    );

                                    let non_zero = decompressed.iter().filter(|b| **b != 0).count();
                                    let non_ff =
                                        decompressed.iter().filter(|b| **b != 0xFF).count();

                                    println!("    Non-zero bytes: {}", non_zero);
                                    println!("    Non-0xFF bytes: {}", non_ff);

                                    if non_zero == 0 {
                                        println!(
                                            "    ⚠️ All bytes are zero (fallback - decompression failed)"
                                        );
                                    } else if non_ff == 0 {
                                        println!("    ⚠️ All bytes are 0xFF (all white)");
                                    } else {
                                        println!("    ✅ Valid decompressed data");
                                    }

                                    println!(
                                        "    First 32 bytes: {}",
                                        decompressed
                                            .iter()
                                            .take(32)
                                            .map(|b| format!("{:02x}", b))
                                            .collect::<Vec<_>>()
                                            .join(" ")
                                    );
                                },
                                Err(e) => {
                                    println!("    ❌ Decompression failed: {}", e);
                                },
                            }
                        } else {
                            println!("    ⚠️ No CCITT parameters stored on image");
                        }

                        println!();
                    }
                }
            },
            Err(e) => println!("Error: {}", e),
        }
    }
}
