using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Xunit;

namespace PdfOxide.Tests
{
    public class OfficeConversionDisposeTests
    {
        private static PdfOxide.Core.PdfDocument OpenSample()
        {
            using var pdf = PdfOxide.Core.Pdf.FromMarkdown("# Title\n\nBody text for the conversion.");
            return PdfOxide.Core.PdfDocument.Open(pdf.SaveToBytes());
        }

        [Fact]
        public void test_office_conversions_on_a_disposed_document_throw_object_disposed()
        {
            var doc = OpenSample();
            doc.Dispose();
            Assert.Throws<ObjectDisposedException>(() => doc.ToDocxBytes());
            Assert.Throws<ObjectDisposedException>(() => doc.ToPptxBytes());
            Assert.Throws<ObjectDisposedException>(() => doc.ToXlsxBytes());
        }

        [Fact]
        public async Task test_disposing_while_office_conversions_run_never_reaches_a_freed_handle()
        {
            for (var round = 0; round < 20; round++)
            {
                var doc = OpenSample();
                var unexpected = new List<Exception>();
                var workers = new List<Task>();
                for (var i = 0; i < 3; i++)
                {
                    var convert = i switch
                    {
                        0 => (Func<byte[]>)doc.ToDocxBytes,
                        1 => doc.ToPptxBytes,
                        _ => doc.ToXlsxBytes,
                    };
                    workers.Add(Task.Run(() =>
                    {
                        for (var n = 0; n < 20; n++)
                        {
                            try { convert(); }
                            catch (ObjectDisposedException) { return; }
                            catch (Exception e) { lock (unexpected) unexpected.Add(e); return; }
                        }
                    }));
                }
                Thread.Sleep(2);
                doc.Dispose();
                await Task.WhenAll(workers);
                Assert.Empty(unexpected);
            }
        }
    }
}
