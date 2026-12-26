// Coverage for the Kotlin facade over the Java binding. Self-contained: builds
// its own PDF from Markdown, exercises the main Java entry points, AND invokes
// every Kotlin facade extension (Optional -> nullable) at least once — matching
// the "one test per public member" standard of the other pdf_oxide bindings.
package fyi.oxide.pdf

import fyi.oxide.pdf.annotation.Annotation
import fyi.oxide.pdf.annotation.AnnotationType
import fyi.oxide.pdf.compliance.ActionType
import fyi.oxide.pdf.compliance.PdfALevel
import fyi.oxide.pdf.diagnostic.PdfWarning
import fyi.oxide.pdf.form.FormField
import fyi.oxide.pdf.form.FormFieldType
import fyi.oxide.pdf.geometry.BBox
import java.util.Optional
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

private const val MD = "# Alpha Heading\n\nHello world from the Kotlin facade. Beta gamma delta.\n"

private fun sampleBytes(): ByteArray = Pdf.fromMarkdown(MD).use { it.save() }

class ApiCoverageTest {
    // ── Java entry points ───────────────────────────────────────────────────
    @Test fun pdfFromMarkdownAndSave() {
        val bytes = sampleBytes()
        assertTrue(bytes.size > 100)
        assertEquals('%'.code.toByte(), bytes[0])
    }

    @Test fun documentOpenAndCoreExtraction() {
        PdfDocument.open(sampleBytes()).use { doc ->
            assertTrue(doc.isOpen)
            assertTrue(doc.pageCount() >= 1)
            assertTrue(doc.extractText(0).let { it.contains("Hello") || it.contains("Alpha") })
            assertTrue(doc.toMarkdown().isNotEmpty())
            assertTrue(doc.toHtml().contains("<"))
        }
    }

    @Test fun pageElementExtraction() {
        PdfDocument.open(sampleBytes()).use { doc ->
            val page = doc.page(0)
            assertTrue(page.width() > 0 && page.height() > 0)
            assertTrue(page.words().isNotEmpty())
            assertTrue(
                page
                    .words()
                    .first()
                    .text()
                    .isNotEmpty(),
            )
            assertTrue(
                page
                    .words()
                    .first()
                    .bbox()
                    .width() >= 0,
            )
            assertNotNull(page.lines())
            assertNotNull(page.chars())
            assertNotNull(page.tables())
            assertNotNull(page.images())
            assertNotNull(page.imageHandles())
            assertNotNull(page.annotations())
        }
    }

    @Test fun searchAndForms() {
        PdfDocument.open(sampleBytes()).use { doc ->
            val matches = doc.search("Hello")
            assertTrue(matches.isNotEmpty())
            assertTrue(matches.first().text().contains("Hello"))
            assertNotNull(doc.formFields())
        }
    }

    @Test fun prepareAndClearSearchIndex() {
        PdfDocument.open(sampleBytes()).use { doc ->
            doc.prepareSearch()
            assertTrue(doc.search("Hello").isNotEmpty())
            doc.clearSearchIndex()
            assertTrue(doc.search("Hello").isNotEmpty())
        }
    }

    @Test fun renderPage() {
        PdfDocument.open(sampleBytes()).use { doc ->
            assertTrue(doc.render(0).size > 100)
        }
    }

    @Test fun pdfAConverterRoundTrip() {
        val result = PdfAConverter.convert(sampleBytes(), PdfALevel.A_2B)
        assertTrue(result.convertedPdf().size > 100)
        PdfDocument.open(result.convertedPdf()).use { doc -> assertEquals(1, doc.pageCount()) }
    }

    @Test fun pdfAConverterRejectsPdfA4() {
        assertTrue(
            runCatching { PdfAConverter.convert(sampleBytes(), PdfALevel.A_4) }
                .exceptionOrNull() is fyi.oxide.pdf.exception.PdfUnsupportedException,
        )
    }

    @Test fun documentEditorRoundTrip() {
        DocumentEditor.open(sampleBytes()).use { ed ->
            assertTrue(ed.isOpen)
            ed.scrubMetadata()
            assertTrue(ed.save().size > 100)
        }
    }

    @Test fun autoExtractorAndAutoResultExtensions() {
        PdfDocument.open(sampleBytes()).use { doc ->
            val result = AutoExtractor.of(doc).extractDocument()
            assertTrue(result.text().let { it.contains("Hello") || it.contains("Alpha") })
            // AutoResult.markdownOrNull / htmlOrNull (Optional -> nullable)
            val md: String? = result.markdownOrNull()
            val html: String? = result.htmlOrNull()
            assertTrue(md == null || md.isNotEmpty())
            assertTrue(html == null || html.isNotEmpty())
        }
    }

    // ── Facade extensions: every Optional -> nullable converter ──────────────
    @Test fun genericOrNull() {
        assertEquals("x", Optional.of("x").orNull())
        assertNull(Optional.empty<String>().orNull())
    }

    @Test fun documentMetadataOrNull() {
        PdfDocument.open(sampleBytes()).use { doc ->
            assertTrue(doc.producerOrNull().let { it == null || it.isNotEmpty() })
            assertTrue(doc.creatorOrNull().let { it == null || it.isNotEmpty() })
        }
    }

    @Test fun documentInfoReadsTheInformationDictionary() {
        PdfDocument.open(sampleBytes()).use { doc ->
            val info = doc.documentInfo()
            assertEquals(doc.producerOrNull(), info.producerOrNull())
            assertEquals("pdf_oxide", info.creatorOrNull())
            assertTrue(info.producerOrNull()!!.startsWith("pdf_oxide "))
            assertNull(info.keywordsOrNull())
            // Every converter is callable and yields a value or null.
            listOf(
                info.titleOrNull(),
                info.authorOrNull(),
                info.subjectOrNull(),
                info.creationDateOrNull(),
                info.modificationDateOrNull(),
            ).forEach { assertTrue(it == null || it.isNotEmpty()) }
        }
    }

    @Test fun viewerSettingsAndOpenActionAreJson() {
        PdfDocument
            .open(
                java.nio.file.Paths
                    .get("../tests/fixtures/viewer_settings_open_action.pdf"),
            ).use { doc ->
                assertTrue(doc.viewerSettingsJson().contains("\"page_mode\":\"UseOutlines\""))
                val action = assertNotNull(doc.openActionJsonOrNull())
                assertTrue(action.contains("\"kind\":\"destination\""))
                assertTrue(action.contains("\"fit\":\"Fit\""))
            }
        PdfDocument.open(sampleBytes()).use { doc ->
            assertTrue(doc.viewerSettingsJson().contains("\"page_mode\":\"UseNone\""))
        }
    }

    @Test fun documentReadsConversionOptionsAndTextOrderAreReachable() {
        PdfDocument
            .open(
                java.nio.file.Paths
                    .get("../tests/fixtures/read_surface.pdf"),
            ).use { doc ->
                assertTrue(doc.effectiveMetadataJson().contains("\"title\":\"Read surface\""))
                assertEquals("2.0", doc.pageUserUnitJson(0))
                assertEquals("\"Structure\"", doc.pageTabOrderJson(0))
                assertTrue(doc.nameTreeJson("Dests").contains("\"name\":\"Intro\""))
                val out = doc.toPlainText(0, mapOf("include_artifacts" to false))
                assertTrue(!out.contains("Running header") && out.contains("Ledger"))
                val spans = doc.page(0).spansJson(fyi.oxide.pdf.text.ReadingOrder.CONTENT_STREAM)
                assertTrue(spans.indexOf("\"tail\"") < spans.indexOf("\"Title\""))
                val chars = doc.page(0).charsJson(fyi.oxide.pdf.text.ReadingOrder.TOP_TO_BOTTOM)
                assertTrue(chars.contains("\"font_ascent\":0.8"))
            }
    }

    @Test fun charactersAreReadWithoutToUnicodeWhenAsked() {
        PdfDocument
            .open(
                java.nio.file.Paths
                    .get("../tests/fixtures/to_unicode_one_letter_off.pdf"),
            ).use { doc ->
                val page = doc.page(0)
                assertEquals("tbu", page.chars().joinToString("") { it.asString() })
                assertEquals("sat", page.chars(false).joinToString("") { it.asString() })
            }
    }

    @Test fun formFieldOrNull() {
        // No form fields in the sample, so construct the reachable value type.
        val withValue = FormField("f", FormFieldType.TEXT, "v", BBox(0.0, 0.0, 1.0, 1.0), 0)
        assertEquals("v", withValue.valueOrNull())
        assertNotNull(withValue.bboxOrNull())
        val empty = FormField("g", FormFieldType.CHECKBOX, null, null, 0)
        assertNull(empty.valueOrNull())
        assertNull(empty.bboxOrNull())
    }

    @Test fun annotationOrNull() {
        val a = Annotation(AnnotationType.LINK, 0, BBox(0.0, 0.0, 1.0, 1.0), "note", "https://oxide.fyi")
        assertEquals("note", a.contentsOrNull())
        assertEquals("https://oxide.fyi", a.uriOrNull())
        val bare = Annotation(AnnotationType.TEXT, 0, BBox(0.0, 0.0, 1.0, 1.0), null, null)
        assertNull(bare.contentsOrNull())
        assertNull(bare.uriOrNull())
    }

    @Test fun validationViolationOrNull() {
        val v =
            fyi.oxide.pdf.compliance
                .ValidationViolation("RULE-1", "desc", 3)
        assertEquals(3, v.pageIndexOrNull())
        val docLevel =
            fyi.oxide.pdf.compliance
                .ValidationViolation("RULE-2", "desc", null)
        assertNull(docLevel.pageIndexOrNull())
    }

    @Test fun conversionActionOrNull() {
        val withCode =
            fyi.oxide.pdf.compliance
                .ConversionAction(ActionType.EMBEDDED_FONT, "desc", "XMP-002")
        assertEquals("XMP-002", withCode.fixedErrorCodeOrNull())
        val bare =
            fyi.oxide.pdf.compliance
                .ConversionAction(ActionType.EMBEDDED_FONT, "desc", null)
        assertNull(bare.fixedErrorCodeOrNull())
    }

    // ── Structured diagnostics are reachable from Kotlin ───────────────────
    @Test fun structuredWarningsAreRecordsOnADamagedDocumentAndNoneOnAGoodOne() {
        PdfDocument.open(sampleBytes()).use { doc ->
            assertTrue(doc.structuredWarnings().isEmpty())
        }
        // The same file with its trailer cut off is read by recovery, which says so.
        val damaged = sampleBytes().let { it.copyOf(it.size - 40) }
        PdfDocument.open(damaged).use { doc ->
            doc.pageCount()
            val warnings: List<PdfWarning> = doc.structuredWarnings()
            assertTrue(warnings.isNotEmpty(), "a damaged file reports what recovery did")
            assertTrue(warnings.all { it.category().isNotEmpty() && it.message().isNotEmpty() })
        }
    }

    @Test fun warningWithAnUnknownCategoryAndNoPageParses() {
        val w =
            PdfWarning
                .parseList(
                    "[{\"category\":\"a_future_category\",\"page\":null,\"message\":\"m\",\"spec_section\":null}]",
                ).single()
        assertEquals("a_future_category", w.category())
        assertNull(w.page())
        assertTrue(w.isDocumentScoped)
    }

    @Test fun signingIntoAnExistingSignatureFieldRoundTrips() {
        val fixtures =
            java.nio.file.Paths
                .get("../tests/fixtures")
        val pdf =
            java.nio.file.Files
                .readAllBytes(fixtures.resolve("empty_signature_field.pdf"))
        val signer = PdfSigner.fromPkcs12(fixtures.resolve("test_signing.p12"), "testpass")
        val signed = signer.signIntoField(pdf, "Approval", "Approved", null)
        assertTrue(signed.size > pdf.size)
        PdfDocument.open(signed).use { assertEquals(1, it.pageCount()) }
        kotlin.test.assertFailsWith<fyi.oxide.pdf.exception.PdfException> { signer.signIntoField(pdf, "Missing") }
    }
}
