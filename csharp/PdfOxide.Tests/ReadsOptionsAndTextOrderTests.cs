using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using PdfOxide.Core;
using PdfOxide.Exceptions;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// The document and page reads, the conversion options, the content-stream
    /// text order and the declared font metrics are reachable from C#. Surface
    /// only: each method exists, answers in its shape on the shared synthetic
    /// fixture, and one value round-trips; semantics are tested in Rust.
    /// </summary>
    public class ReadsOptionsAndTextOrderTests
    {
        private static string Fixture(string name = "read_surface.pdf")
        {
            var dir = AppContext.BaseDirectory;
            while (!string.IsNullOrEmpty(dir))
            {
                var candidate = Path.Combine(dir, "tests", "fixtures", name);
                if (File.Exists(candidate))
                    return candidate;
                dir = Path.GetDirectoryName(dir);
            }
            throw new FileNotFoundException($"Could not locate fixture {name}");
        }

        private static string Shape(JsonElement? v) => v is null ? "null" : v.Value.ValueKind switch
        {
            JsonValueKind.Object => "object",
            JsonValueKind.Array => "array",
            JsonValueKind.Number => "number",
            JsonValueKind.String => "string",
            _ => "other",
        };

        [Fact]
        public void EveryDocumentAndPageReadAnswersInItsShape()
        {
            using var doc = PdfDocument.Open(Fixture());
            var documentReads = new (string Want, Func<JsonElement?> Read)[]
            {
                ("object", doc.GetEffectiveMetadata),
                ("array", doc.GetFileIdentifier),
                ("null", doc.GetOptionalContent),
                ("array", doc.GetDocumentAdditionalActions),
                ("array", doc.GetSignatureFieldConstraints),
                ("array", doc.GetPdfExtensions),
                ("array", doc.GetCollectionItems),
                ("array", doc.GetAlternatePresentations),
                ("array", doc.GetRelatedFiles),
                ("array", doc.GetDocumentJavascript),
                ("null", doc.GetWebCapture),
            };
            foreach (var (want, read) in documentReads)
                Assert.Equal(want, Shape(read()));
            var pageReads = new (string Want, Func<int, JsonElement?> Read)[]
            {
                ("null", doc.GetPageXmpMetadata),
                ("null", doc.GetPageThumbnail),
                ("object", doc.GetPageTransition),
                ("number", doc.GetPageUserUnit),
                ("string", doc.GetPageTabOrder),
                ("number", doc.GetPageDisplayDuration),
                ("object", doc.GetPageLastModified),
                ("array", doc.GetPageFontDescriptors),
                ("array", doc.GetPageViewports),
                ("null", doc.GetSeparationInfo),
                ("null", doc.GetPageBoxColorInfo),
                ("array", doc.GetPageAdditionalActions),
                ("array", doc.GetThreeD),
                ("array", doc.GetRichMedia),
            };
            foreach (var (want, read) in pageReads)
                Assert.Equal(want, Shape(read(0)));
            Assert.Equal("Intro", doc.GetNameTree("Dests")!.Value[0].GetProperty("name").GetString());
            Assert.Null(doc.GetStructureElementById("no-such-id"));
            Assert.Equal(0, doc.GetAssociatedFiles()!.Value.GetArrayLength());
            Assert.Equal("SyntheticApp", doc.GetPieceInfo()!.Value[0].GetProperty("application").GetString());
            Assert.Equal(0, doc.GetPieceInfo(0)!.Value.GetArrayLength());
            Assert.ThrowsAny<PdfException>(() => doc.GetNameTree("NoSuchTree"));
        }

        [Fact]
        public void TheReadsRoundTripTheFixtureValues()
        {
            using var doc = PdfDocument.Open(Fixture());
            Assert.Equal("Read surface", doc.GetEffectiveMetadata()!.Value.GetProperty("title").GetString());
            Assert.Equal(2.0, doc.GetPageUserUnit(0)!.Value.GetDouble());
            Assert.Equal("Structure", doc.GetPageTabOrder(0)!.Value.GetString());
        }

        [Fact]
        public void TheConversionsTakeOptionsAndRefuseAnUnknownOne()
        {
            using var doc = PdfDocument.Open(Fixture());
            var off = new Dictionary<string, object?> { ["include_artifacts"] = false };
            Assert.Contains("Running header", doc.ToPlainText(0));
            foreach (var output in new[]
            {
                doc.ToMarkdown(0, off), doc.ToHtml(0, off), doc.ToPlainText(0, off),
                doc.ToMarkdownAll(off), doc.ToHtmlAll(off), doc.ToPlainTextAll(off),
            })
            {
                Assert.DoesNotContain("Running header", output);
                Assert.Contains("Ledger", output);
            }
            Assert.ThrowsAny<PdfException>(() =>
                doc.ToHtml(0, new Dictionary<string, object?> { ["include_artefacts"] = false }));
        }

        [Fact]
        public void SpansAndCharsComeInContentStreamOrder()
        {
            using var doc = PdfDocument.Open(Fixture());
            var spans = doc.GetPageElements(0, ReadingOrder.ContentStream).EnumerateArray().ToList();
            var drawn = spans.Select(s => s.GetProperty("text").GetString())
                .Where(t => t is "tail" or "Title" or "Bo" or "dy").ToList();
            Assert.Equal(new[] { "tail", "Title", "Bo", "dy" }, drawn);
            var seq = spans.Select(s => s.GetProperty("sequence").GetInt64()).ToList();
            Assert.Equal(seq.OrderBy(x => x), seq);
            var chars = doc.ExtractCharRecords(0, ReadingOrder.ContentStream).Select(c => c.Sequence).ToList();
            Assert.Equal(chars.OrderBy(x => x), chars);
            Assert.ThrowsAny<PdfException>(() => doc.ExtractCharRecords(0, ReadingOrder.ColumnAware));
        }

        [Fact]
        public void CharsCarryTheirMetricsAndTheDeclaredFontMetrics()
        {
            using var doc = PdfDocument.Open(Fixture());
            var l = doc.ExtractCharRecords(0).First(c => c.Codepoint == 'L');
            Assert.NotNull(l.FontAscent);
            Assert.Equal(0.8f, l.FontAscent!.Value, 3);
            Assert.Equal(-0.2f, l.FontDescent!.Value, 3);
            Assert.True(l.Ascent > 0 && l.Descent < 0 && l.RenderedAdvance > 0);
            Assert.Equal(6, l.Matrix!.Length);
            Assert.Equal(3, l.Color.Length);
            Assert.All(l.Color, v => Assert.InRange(v, 0f, 1f));
            Assert.True(l.StrokeColor is null || l.StrokeColor.Length == 3);
            Assert.InRange(l.RenderMode, (byte)0, (byte)7);
            Assert.Equal(l.RenderMode != 3 && l.RenderMode != 7, l.IsVisible);
        }

        [Fact]
        public void CharsAreReadWithoutToUnicodeWhenAsked()
        {
            using var doc = PdfDocument.Open(Fixture("to_unicode_one_letter_off.pdf"));
            string Read(bool useToUnicode) => string.Concat(
                doc.ExtractCharRecords(0, ReadingOrder.TopToBottom, useToUnicode)
                    .Select(c => char.ConvertFromUtf32(c.Codepoint)));
            Assert.Equal("tbu", Read(true));
            Assert.Equal("sat", Read(false));
        }
    }
}
