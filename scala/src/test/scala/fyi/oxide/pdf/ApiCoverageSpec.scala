// Coverage for the Scala facade over the Java binding. Self-contained: builds
// its own PDF from Markdown, exercises the main Java entry points, AND invokes
// every Scala facade extension (Optional -> Option, List -> Seq) at least once —
// matching the "one test per public member" standard of the other bindings.
package fyi.oxide.pdf

import fyi.oxide.pdf.annotation.{Annotation, AnnotationType}
import fyi.oxide.pdf.compliance.{ActionType, ConversionAction, PdfALevel, ValidationViolation}
import fyi.oxide.pdf.diagnostic.PdfWarning
import fyi.oxide.pdf.exception.PdfUnsupportedException
import fyi.oxide.pdf.form.{FormField, FormFieldType}
import fyi.oxide.pdf.geometry.BBox
import org.scalatest.funsuite.AnyFunSuite

import java.util.Optional
import scala.util.Using

class ApiCoverageSpec extends AnyFunSuite:
  private val md = "# Alpha Heading\n\nHello world from the Scala facade. Beta gamma delta.\n"

  private def samplePdf(): Array[Byte] =
    Using.resource(Pdf.fromMarkdown(md))(_.save())

  // ── Java entry points ─────────────────────────────────────────────────────
  test("Pdf.fromMarkdown + save"):
    val bytes = samplePdf()
    assert(bytes.length > 100)
    assert(bytes(0) == '%'.toByte)

  test("PdfDocument open + core extraction"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      assert(doc.isOpen)
      assert(doc.pageCount() >= 1)
      val text = doc.extractText(0)
      assert(text.contains("Hello") || text.contains("Alpha"))
      assert(doc.toMarkdown().nonEmpty)
      assert(doc.toHtml().contains("<"))

  test("PdfPage element extraction as Seq (every *Seq extension)"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      val page = doc.page(0)
      assert(page.width() > 0 && page.height() > 0)
      assert(page.wordsSeq.nonEmpty)
      assert(page.wordsSeq.head.text.nonEmpty)
      assert(page.wordsSeq.head.bbox.width > 0)
      assert(page.linesSeq.size == page.lines.size)
      assert(page.charsSeq.size == page.chars.size)
      assert(page.tablesSeq.size == page.tables.size)
      assert(page.imagesSeq.size == page.images.size)
      assert(page.imageHandlesSeq.size == page.imageHandles.size)
      assert(page.annotationsSeq.size == page.annotations.size)

  test("PdfDocument Seq extensions (formFieldsSeq / pagesSeq / searchSeq)"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      assert(doc.formFieldsSeq.size == doc.formFields.size)
      assert(doc.pagesSeq.size == doc.pageCount())
      val matches = doc.searchSeq("Hello")
      assert(matches.nonEmpty)
      assert(matches.head.text.contains("Hello"))

  test("PdfDocument prepareSearch / clearSearchIndex"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      doc.prepareSearch()
      assert(doc.searchSeq("Hello").nonEmpty)
      doc.clearSearchIndex()
      assert(doc.searchSeq("Hello").nonEmpty)

  test("PdfAConverter round-trip"):
    val result = PdfAConverter.convert(samplePdf(), PdfALevel.A_2B)
    assert(result.convertedPdf().length > 100)
    Using.resource(PdfDocument.open(result.convertedPdf()))(doc => assert(doc.pageCount() == 1))
    assert(result.actionsSeq.size == result.actions.size) // List -> Seq keeps every element
    assert(result.errorsSeq.size == result.errors.size)

  test("PdfAConverter rejects PDF/A-4"):
    assertThrows[PdfUnsupportedException]:
      PdfAConverter.convert(samplePdf(), PdfALevel.A_4)

  test("render page"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      assert(doc.render(0).length > 100)

  test("DocumentEditor round-trip"):
    Using.resource(DocumentEditor.open(samplePdf())): ed =>
      assert(ed.isOpen)
      ed.scrubMetadata()
      assert(ed.save().length > 100)

  test("AutoExtractor + AutoResult Option/Seq extensions"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      val r = AutoExtractor.of(doc).extractDocument()
      assert(r.text.contains("Hello") || r.text.contains("Alpha"))
      assert(r.markdownOption.forall(_.nonEmpty)) // Optional -> Option
      assert(r.htmlOption.forall(_.nonEmpty))
      assert(r.pagesNeedingOcrSeq.size == r.pagesNeedingOcr.size) // List -> Seq

  // ── Facade extensions: every Optional -> Option converter ──────────────────
  test("generic toOption"):
    assert(Optional.of("x").toOption.contains("x"))
    assert(Optional.empty[String]().toOption.isEmpty)

  test("PdfDocument metadata Option"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      assert(doc.producerOption.forall(_.nonEmpty))
      assert(doc.creatorOption.forall(_.nonEmpty))

  test("documentInfo reads the information dictionary"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      val info = doc.documentInfo
      assert(info.producerOption == doc.producerOption)
      assert(info.creatorOption.contains("pdf_oxide"))
      assert(info.keywordsOption.isEmpty)
      Seq(
        info.titleOption,
        info.authorOption,
        info.subjectOption,
        info.creationDateOption,
        info.modificationDateOption
      ).foreach(o => assert(o.forall(_.nonEmpty)))

  test("viewer settings and open action are JSON"):
    val path = java.nio.file.Paths.get("../tests/fixtures/viewer_settings_open_action.pdf")
    Using.resource(PdfDocument.open(path)): doc =>
      assert(doc.viewerSettingsJson.contains("\"page_mode\":\"UseOutlines\""))
      val action = doc.openActionJsonOption
      assert(action.exists(_.contains("\"kind\":\"destination\"")))
      assert(action.exists(_.contains("\"fit\":\"Fit\"")))

  test("document reads, conversion options and text order are reachable"):
    val path = java.nio.file.Paths.get("../tests/fixtures/read_surface.pdf")
    Using.resource(PdfDocument.open(path)): doc =>
      assert(doc.effectiveMetadataJson.contains("\"title\":\"Read surface\""))
      assert(doc.pageUserUnitJson(0) == "2.0")
      assert(doc.pageTabOrderJson(0) == "\"Structure\"")
      assert(doc.nameTreeJson("Dests").contains("\"name\":\"Intro\""))
      val out = doc.toPlainText(0, java.util.Map.of("include_artifacts", false))
      assert(!out.contains("Running header") && out.contains("Ledger"))
      val spans = doc.page(0).spansJson(fyi.oxide.pdf.text.ReadingOrder.CONTENT_STREAM)
      assert(spans.indexOf("\"tail\"") < spans.indexOf("\"Title\""))
      val chars = doc.page(0).charsJson(fyi.oxide.pdf.text.ReadingOrder.TOP_TO_BOTTOM)
      assert(chars.contains("\"font_ascent\":0.8"))

  test("characters are read without /ToUnicode when asked"):
    val path = java.nio.file.Paths.get("../tests/fixtures/to_unicode_one_letter_off.pdf")
    Using.resource(PdfDocument.open(path)): doc =>
      val page = doc.page(0)
      assert(page.charsSeq.map(_.asString).mkString == "tbu")
      assert(page.charsSeq(useToUnicode = false).map(_.asString).mkString == "sat")

  test("FormField Option extensions"):
    val withValue = FormField("f", FormFieldType.TEXT, "v", BBox(0.0, 0.0, 1.0, 1.0), 0)
    assert(withValue.valueOption.contains("v"))
    assert(withValue.bboxOption.isDefined)
    val empty = FormField("g", FormFieldType.CHECKBOX, null, null, 0)
    assert(empty.valueOption.isEmpty)
    assert(empty.bboxOption.isEmpty)

  test("Annotation Option extensions"):
    val a =
      Annotation(AnnotationType.LINK, 0, BBox(0.0, 0.0, 1.0, 1.0), "note", "https://oxide.fyi")
    assert(a.contentsOption.contains("note"))
    assert(a.uriOption.contains("https://oxide.fyi"))
    val bare = Annotation(AnnotationType.TEXT, 0, BBox(0.0, 0.0, 1.0, 1.0), null, null)
    assert(bare.contentsOption.isEmpty)
    assert(bare.uriOption.isEmpty)

  test("ValidationViolation Option extension"):
    assert(ValidationViolation("RULE-1", "desc", 3).pageIndexOption.contains(3))
    assert(ValidationViolation("RULE-2", "desc", null).pageIndexOption.isEmpty)

  test("ConversionAction Option extension"):
    val withCode = ConversionAction(ActionType.EMBEDDED_FONT, "desc", "XMP-002")
    assert(withCode.fixedErrorCodeOption.contains("XMP-002"))
    val bare = ConversionAction(ActionType.EMBEDDED_FONT, "desc", null)
    assert(bare.fixedErrorCodeOption.isEmpty)

  // ── Structured diagnostics are reachable from Scala ───────────────────────
  test("structuredWarnings: records on a damaged document, none on a good one"):
    Using.resource(PdfDocument.open(samplePdf())): doc =>
      assert(doc.structuredWarnings().isEmpty)
    // The same file with its trailer cut off is read by recovery, which says so.
    val good = samplePdf()
    val damaged = java.util.Arrays.copyOf(good, good.length - 40)
    Using.resource(PdfDocument.open(damaged)): doc =>
      doc.pageCount()
      val warnings = doc.structuredWarnings()
      assert(!warnings.isEmpty, "a damaged file reports what recovery did")
      warnings.forEach: w =>
        assert(w.category().nonEmpty && w.message().nonEmpty)

  test("a warning with an unknown category and no page parses"):
    val w = PdfWarning
      .parseList(
        """[{"category":"a_future_category","page":null,"message":"m","spec_section":null}]"""
      )
      .get(0)
    assert(w.category() == "a_future_category")
    assert(w.page() == null)
    assert(w.isDocumentScoped)

  test("signing into an existing signature field round-trips"):
    val fixtures = java.nio.file.Paths.get("../tests/fixtures")
    val pdf = java.nio.file.Files.readAllBytes(fixtures.resolve("empty_signature_field.pdf"))
    val signer = PdfSigner.fromPkcs12(fixtures.resolve("test_signing.p12"), "testpass")
    val signed = signer.signIntoField(pdf, "Approval", "Approved", null)
    assert(signed.length > pdf.length)
    Using.resource(PdfDocument.open(signed))(doc => assert(doc.pageCount() == 1))
    assertThrows[fyi.oxide.pdf.exception.PdfException](signer.signIntoField(pdf, "Missing"))
