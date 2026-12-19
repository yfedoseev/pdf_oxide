using System.Linq;
using PdfOxide.Core;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// A search match carries the box of each text run it touches and whether
    /// those boxes were measured; a PDF/X result lists its warnings and the
    /// rules it did not check. Surface only: the measuring is tested in Rust.
    /// </summary>
    public class SearchMatchSurfaceTests
    {
        private static PdfDocument TwoLines()
        {
            using var pdf = Pdf.FromText("One Two\nThree Four");
            return PdfDocument.Open(pdf.SaveToBytes());
        }

        [Fact]
        public void SearchMatchCarriesItsRunBoxes()
        {
            using var doc = TwoLines();
            var match = Assert.Single(doc.SearchAllMatches("Two Three", caseSensitive: true));
            Assert.Equal(0, match.Page);
            Assert.Equal(2, match.SpanBoxes.Count);
            foreach (var box in match.SpanBoxes)
            {
                Assert.True(box.Width > 0 && box.Height > 0);
                Assert.True(box.X >= match.X - 0.01f && box.X + box.Width <= match.X + match.Width + 0.01f);
            }
            Assert.True(match.BboxFromGlyphs);
            Assert.Equal(match.SpanBoxes, Assert.Single(doc.SearchPageMatches(0, "Two Three", true)).SpanBoxes);
        }

        [Fact]
        public void PdfXResultListsWarningsAndUncheckedRules()
        {
            using var doc = TwoLines();
            var r = PdfValidator.ValidatePdfX(doc, PdfXLevel.X4);
            Assert.NotNull(r.Warnings);
            Assert.NotEmpty(r.UncheckedRules);
            Assert.All(r.UncheckedRules, rule => Assert.False(string.IsNullOrEmpty(rule)));
        }
    }
}
