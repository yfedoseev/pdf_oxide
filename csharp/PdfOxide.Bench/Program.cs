// Cross-language benchmark — C# binding.
//
// Emits NDJSON matching the Rust baseline (bench/rust_bench.rs) so results
// can be aggregated and compared.
//
// Run with:
//   dotnet run --project csharp/PdfOxide.Bench -c Release -- bench_fixtures/tiny.pdf ...
using System;
using System.Diagnostics;
using System.IO;
using System.Text.Json;

namespace PdfOxide.Bench;

internal static class Program
{
    private const int Iterations = 5;

    private record FixtureResult(
        string Language,
        string Fixture,
        long SizeBytes,
        long OpenNs,
        long ExtractPage0Ns,
        long ExtractAllNs,
        long SearchNs,
        long ExtractWordsNs,
        long ExtractCharsNs,
        long ExtractLinesNs,
        long ExtractTablesNs,
        long? RenderPage0Ns,
        int? RenderBytes,
        int PageCount,
        int TextLen,
        int WordCount,
        int CharCount,
        int LineCount,
        int TableCount);

    // Runs read on every page; answers the time it took and the items read.
    private static (long Ns, int Count) TimeEveryPage(int pageCount, Func<int, int> read)
    {
        long start = Stopwatch.GetTimestamp();
        int total = 0;
        for (int i = 0; i < pageCount; i++) total += read(i);
        return (NanosSince(start), total);
    }

    private static long NanosSince(long startTicks)
    {
        long elapsedTicks = Stopwatch.GetTimestamp() - startTicks;
        return (long)(elapsedTicks * (1_000_000_000.0 / Stopwatch.Frequency));
    }

    private static FixtureResult BenchFixture(string path)
    {
        var size = new FileInfo(path).Length;
        var fixture = Path.GetFileName(path);

        // Warm-up pass (not measured) — exercises every code path we're
        // about to measure so per-call JIT costs are amortized away.
        {
            using var doc = PdfOxide.Core.PdfDocument.Open(path);
            _ = doc.ExtractText(0);
            _ = doc.SearchAll("the", false);
        }

        // Open (average).
        long openTotal = 0;
        for (int i = 0; i < Iterations; i++)
        {
            long start = Stopwatch.GetTimestamp();
            using var doc = PdfOxide.Core.PdfDocument.Open(path);
            openTotal += NanosSince(start);
        }
        long openNs = openTotal / Iterations;

        // Extract page 0 (average) + all pages + search on a single open doc.
        using var reused = PdfOxide.Core.PdfDocument.Open(path);
        int pageCount = reused.PageCount;

        long p0Total = 0;
        int textLen = 0;
        for (int i = 0; i < Iterations; i++)
        {
            long start = Stopwatch.GetTimestamp();
            var text = reused.ExtractText(0);
            p0Total += NanosSince(start);
            // Report UTF-8 byte count (not string.Length which counts UTF-16
            // code units) so the number is directly comparable to Go/Rust
            // across the bench harness.
            textLen = text == null ? 0 : System.Text.Encoding.UTF8.GetByteCount(text);
        }
        long extractPage0Ns = p0Total / Iterations;

        long allStart = Stopwatch.GetTimestamp();
        for (int i = 0; i < pageCount; i++)
        {
            _ = reused.ExtractText(i);
        }
        long extractAllNs = NanosSince(allStart);

        long searchStart = Stopwatch.GetTimestamp();
        _ = reused.SearchAll("the", false);
        long searchNs = NanosSince(searchStart);

        // The list reads, every page: one value per word, character, line or
        // table crosses the binding, where the reads above return one string.
        var words = TimeEveryPage(pageCount, p => reused.ExtractWords(p).Length);
        var chars = TimeEveryPage(pageCount, p => reused.ExtractCharRecords(p).Length);
        var lines = TimeEveryPage(pageCount, p => reused.ExtractTextLines(p).Length);
        var tables = TimeEveryPage(pageCount, p => reused.ExtractTables(p).Length);
        var render = RenderPage0(reused);

        return new FixtureResult(
            "csharp",
            fixture,
            size,
            openNs,
            extractPage0Ns,
            extractAllNs,
            searchNs,
            words.Ns,
            chars.Ns,
            lines.Ns,
            tables.Ns,
            render?.Ns,
            render?.Bytes,
            pageCount,
            textLen,
            words.Count,
            chars.Count,
            lines.Count,
            tables.Count);
    }

    // Page 0 rendered to PNG at the default 150 dpi (average) and the PNG's
    // size; null when the native library was built without rendering.
    private static (long Ns, int Bytes)? RenderPage0(PdfOxide.Core.PdfDocument doc)
    {
        byte[] png;
        try
        {
            png = doc.RenderPage(0);
        }
        catch (Exception)
        {
            return null;
        }
        long total = 0;
        for (int i = 0; i < Iterations; i++)
        {
            long start = Stopwatch.GetTimestamp();
            png = doc.RenderPage(0);
            total += NanosSince(start);
        }
        return (total / Iterations, png.Length);
    }

    public static int Main(string[] args)
    {
        if (args.Length == 0)
        {
            Console.Error.WriteLine("usage: csharp_bench <fixture.pdf>...");
            return 1;
        }

        var options = new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull,
        };

        foreach (var path in args)
        {
            try
            {
                var result = BenchFixture(path);
                Console.WriteLine(JsonSerializer.Serialize(result, options));
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"csharp_bench failed for {path}: {ex.Message}");
                return 2;
            }
        }
        return 0;
    }
}
