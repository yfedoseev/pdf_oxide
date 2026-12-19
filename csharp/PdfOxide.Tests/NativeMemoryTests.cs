using System;
using System.Linq;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// Measures the process's native memory, so it must not run beside other tests:
    /// whatever they allocate would count against it.
    /// </summary>
    [CollectionDefinition("NativeMemory", DisableParallelization = true)]
    public class NativeMemoryCollection
    {
    }

    [Collection("NativeMemory")]
    public class NativeMemoryTests
    {
        [Fact]
        public void test_ExtractImages_ReturnsTheNativeDataBuffer()
        {
            // The library hands each image's bytes over in a buffer the caller
            // must give back with free_bytes. Kept, every read leaks the image's
            // whole size in native memory, invisible to the GC but not to the
            // process: 300 reads of this page's 126 KB image leaked 33 MB.
            const string fixture = "../../../../../tests/fixtures/ocr/auto_image_text_en.pdf";
            using var doc = PdfOxide.Core.PdfDocument.Open(fixture);
            long perRead = doc.ExtractImages(0).Sum(im => (long)im.Data.Length);
            Assert.True(perRead > 100_000, $"the image is too small to measure: {perRead} bytes");
            const int reads = 300;
            var process = System.Diagnostics.Process.GetCurrentProcess();
            for (int i = 0; i < 20; i++) doc.ExtractImages(0);
            GC.Collect();
            GC.WaitForPendingFinalizers();
            process.Refresh();
            long before = process.PrivateMemorySize64;
            for (int i = 0; i < reads; i++) doc.ExtractImages(0);
            GC.Collect();
            GC.WaitForPendingFinalizers();
            process.Refresh();
            long grown = process.PrivateMemorySize64 - before;
            Assert.True(grown < perRead * reads / 4,
                $"native memory grew {grown / 1_000_000} MB over {reads} reads of a {perRead / 1000} KB image");
        }
    }
}
