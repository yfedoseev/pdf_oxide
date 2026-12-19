using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using PdfOxide.Core;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// Threads sharing one document read what one thread reads.
    ///
    /// <see cref="PdfDocument"/> takes a shared read lock, so parallel calls on
    /// one instance really run concurrently in the native library. The Rust
    /// suite pins the semantics; this pins the binding used the way a .NET
    /// caller uses it, over a fixture carrying the hazards of the concurrency
    /// defects that returned another page's text with no error.
    /// </summary>
    public class ConcurrentReadsTests
    {
        private static byte[] Fixture()
        {
            var dir = AppContext.BaseDirectory;
            while (!string.IsNullOrEmpty(dir))
            {
                var candidate = Path.Combine(dir, "tests", "fixtures", "concurrency_hazards.pdf");
                if (File.Exists(candidate))
                    return File.ReadAllBytes(candidate);
                dir = Path.GetDirectoryName(dir);
            }
            throw new FileNotFoundException("concurrency_hazards.pdf not found from " + AppContext.BaseDirectory);
        }

        public static IEnumerable<object[]> Surfaces() => new[]
        {
            new object[] { "ExtractText" },
            new object[] { "ToMarkdown" },
            new object[] { "ToHtml" },
        };

        // The fixture has a page-tree kid the file lacks: that page reports an
        // error, and it must be the same error on every thread.
        private static string Read(PdfDocument doc, string surface, int page)
        {
            try
            {
                return ReadPage(doc, surface, page);
            }
            catch (Exception e)
            {
                return "error: " + e.Message;
            }
        }

        private static string ReadPage(PdfDocument doc, string surface, int page) => surface switch
        {
            "ExtractText" => doc.ExtractText(page),
            "ToMarkdown" => doc.ToMarkdown(page),
            "ToHtml" => doc.ToHtml(page),
            _ => throw new ArgumentException(surface),
        };

        [Theory]
        [MemberData(nameof(Surfaces))]
        public void ParallelReadsOfOneDocumentEqualSerialReads(string surface)
        {
            var data = Fixture();
            string[] want;
            using (var serial = PdfDocument.Open(data))
            {
                want = Enumerable.Range(0, serial.PageCount).Select(i => Read(serial, surface, i)).ToArray();
            }
            var got = new string[want.Length];
            using (var shared = PdfDocument.Open(data))
            {
                Parallel.For(0, want.Length, new ParallelOptions { MaxDegreeOfParallelism = 8 },
                    i => got[i] = Read(shared, surface, i));
            }
            var differ = Enumerable.Range(0, want.Length).Where(i => got[i] != want[i]).ToList();
            Assert.True(differ.Count == 0,
                $"{surface}: {differ.Count} of {want.Length} pages differ from the serial read, first [{string.Join(", ", differ.Take(10))}]");
        }
    }
}
