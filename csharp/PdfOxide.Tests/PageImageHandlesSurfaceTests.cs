using PdfOxide.Core;
using PdfOxide.Exceptions;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// The images a page paints are listed with their size and placement
    /// without decoding them. Surface only: the reading is tested in Rust.
    /// </summary>
    public class PageImageHandlesSurfaceTests
    {
        private const string Fixture = "../../../../../tests/fixtures/image_placements.pdf";

        [Fact]
        public void PageImageHandlesListThePaintedImages()
        {
            using var doc = PdfDocument.Open(Fixture);
            var got = doc.PageImageHandles(0);
            Assert.Equal(3, got.Length);
            var first = got[0];
            Assert.Equal(16, first.Width);
            Assert.Equal(16, first.Height);
            Assert.Equal("DeviceGray", first.Colorspace);
            Assert.Equal(8, first.BitsPerComponent);
            Assert.Equal(new float[] { 200, 0, 0, 100, 50, 60 }, first.Matrix);
            Assert.Equal(new PdfOxide.Geometry.Rect(50, 60, 200, 100), first.Bbox);
            Assert.Equal(90, got[1].Rotation);
            Assert.False(first.IsInline);
            Assert.True(got[2].IsInline);
            Assert.ThrowsAny<PdfException>(() => doc.PageImageHandles(9));
        }
    }
}
