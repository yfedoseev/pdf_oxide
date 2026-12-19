using System;
using PdfOxide.Core;
using PdfOxide.Exceptions;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>The read-only page boxes of an open document.</summary>
    public class PageBoxTests
    {
        private static PdfDocument CreateTestDoc()
        {
            using var pdf = Pdf.FromMarkdown("# Boxes\n\nBody.");
            return PdfDocument.Open(pdf.SaveToBytes());
        }

        [Fact]
        public void Every_page_box_reads_as_a_rectangle_and_defaults_to_the_media_box()
        {
            using var doc = CreateTestDoc();
            var media = doc.GetMediaBox(0);
            Assert.True(media.Width > 0 && media.Height > 0);
            Assert.Equal(media, doc.GetCropBox(0));
            Assert.Equal(media, doc.GetArtBox(0));
            Assert.Equal(media, doc.GetBleedBox(0));
            Assert.Equal(media, doc.GetTrimBox(0));
        }

        [Fact]
        public void A_page_box_of_a_page_the_document_lacks_throws()
        {
            using var doc = CreateTestDoc();
            Assert.ThrowsAny<PdfException>(() => doc.GetMediaBox(99));
            Assert.ThrowsAny<PdfException>(() => doc.GetTrimBox(-1));
        }
    }
}
