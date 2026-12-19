using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using PdfOxide.Core;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// The async and buffer surface: per-page streams as <see cref="IAsyncEnumerable{T}"/>,
    /// a cancellation token on every async call (observed between pages), a lazy
    /// <see cref="PdfDocument.Pages"/>, and the <see cref="ReadOnlyMemory{T}"/> /
    /// <see cref="IBufferWriter{T}"/> overloads. Semantics of the reads are pinned in
    /// the Rust suite; this checks shape, round-trip and cancellation.
    /// </summary>
    public class AsyncStreamingAndBufferSurfaceTests
    {
        // Three pages: one page built from Markdown, merged in twice more.
        private static byte[] ThreePages()
        {
            using var pdf = Pdf.FromMarkdown("# Heading\n\nalpha beta gamma\n");
            var page = pdf.SaveToBytes();
            using var editor = DocumentEditor.OpenFromBytes(page);
            editor.MergeFromBytes(page);
            editor.MergeFromBytes(page);
            return editor.SaveToBytes();
        }

        [Fact]
        public async Task test_text_pages_stream_yields_each_page_as_the_sync_read_does()
        {
            using var doc = PdfDocument.Open(ThreePages());
            var streamed = new List<string>();
            await foreach (var text in doc.ExtractTextPagesAsync())
                streamed.Add(text);
            Assert.Equal(doc.PageCount, streamed.Count);
            for (var i = 0; i < streamed.Count; i++)
                Assert.Equal(doc.ExtractText(i), streamed[i]);
        }

        [Fact]
        public async Task test_markdown_html_and_plain_text_page_streams_yield_one_item_per_page()
        {
            using var doc = PdfDocument.Open(ThreePages());
            var n = doc.PageCount;
            Assert.Equal(n, await CountAsync(doc.ToMarkdownPagesAsync()));
            Assert.Equal(n, await CountAsync(doc.ToHtmlPagesAsync()));
            Assert.Equal(n, await CountAsync(doc.ToPlainTextPagesAsync()));
        }

        [Fact]
        public async Task test_search_stream_yields_the_matches_the_sync_search_finds()
        {
            using var doc = PdfDocument.Open(ThreePages());
            var streamed = new List<(int Page, string Text, float X, float Y, float W, float H)>();
            await foreach (var hit in doc.SearchAllAsync("beta"))
                streamed.Add(hit);
            Assert.Equal(doc.SearchAll("beta").Length, streamed.Count);
            Assert.NotEmpty(streamed);
        }

        [Fact]
        public async Task test_cancelling_a_page_stream_stops_it_before_the_next_page()
        {
            using var doc = PdfDocument.Open(ThreePages());
            Assert.True(doc.PageCount >= 2);
            using var cts = new CancellationTokenSource();
            var seen = 0;
            await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            {
                await foreach (var _ in doc.ExtractTextPagesAsync(cts.Token))
                {
                    seen++;
                    cts.Cancel();
                }
            });
            Assert.Equal(1, seen);
        }

        [Fact]
        public async Task test_with_cancellation_reaches_the_page_stream()
        {
            using var doc = PdfDocument.Open(ThreePages());
            using var cts = new CancellationTokenSource();
            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
            {
                await foreach (var _ in doc.ToMarkdownPagesAsync().WithCancellation(cts.Token)) { }
            });
        }

        [Fact]
        public async Task test_page_stream_on_a_disposed_document_raises_object_disposed()
        {
            var doc = PdfDocument.Open(ThreePages());
            doc.Dispose();
            await Assert.ThrowsAsync<ObjectDisposedException>(async () =>
            {
                await foreach (var _ in doc.ExtractTextPagesAsync()) { }
            });
        }

        [Fact]
        public async Task test_whole_document_and_render_async_calls_match_their_sync_forms()
        {
            using var doc = PdfDocument.Open(ThreePages());
            Assert.Equal(doc.ToMarkdownAll(), await doc.ToMarkdownAllAsync());
            Assert.Equal(doc.ToHtmlAll(), await doc.ToHtmlAllAsync());
            Assert.Equal(doc.ToPlainTextAll(), await doc.ToPlainTextAllAsync());
            Assert.Equal(doc.ExtractAllText(), await doc.ExtractAllTextAsync());
            Assert.Equal(doc.ToMarkdown(0), await doc.ToMarkdownAsync(0));
            Assert.Equal(doc.ToHtml(0), await doc.ToHtmlAsync(0));
            Assert.Equal(doc.ToPlainText(0), await doc.ToPlainTextAsync(0));
            try
            {
                var png = await doc.RenderPageAsync(0, RenderImageFormat.Png);
                Assert.True(png.Length > 8 && png[0] == 0x89 && png[1] == (byte)'P');
                var withOptions = await doc.RenderPageAsync(0, new RenderOptions());
                Assert.NotEmpty(withOptions);
            }
            catch (PdfOxide.Exceptions.UnsupportedFeatureException)
            {
                // A native library built without rendering reports the feature off.
            }
        }

        [Fact]
        public async Task test_every_async_call_refuses_a_token_cancelled_before_it_starts()
        {
            using var doc = PdfDocument.Open(ThreePages());
            using var cts = new CancellationTokenSource();
            cts.Cancel();
            var ct = cts.Token;
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doc.ToMarkdownAllAsync(ct));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doc.ToHtmlAllAsync(ct));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doc.ToPlainTextAllAsync(ct));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doc.ExtractAllTextAsync(ct));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doc.ToMarkdownAsync(0, ct));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doc.ToHtmlAsync(0, ct));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doc.ToPlainTextAsync(0, ct));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => doc.RenderPageAsync(0, RenderImageFormat.Png, ct));
        }

        [Fact]
        public void test_pages_is_a_lazy_view_not_a_materialized_array()
        {
            using var doc = PdfDocument.Open(ThreePages());
            var pages = doc.Pages;
            Assert.IsNotType<Page[]>(pages);
            Assert.Equal(doc.PageCount, pages.Count);
            Assert.Equal(1, pages[1].Index);
            Assert.Equal(Enumerable.Range(0, doc.PageCount), pages.Select(p => p.Index));
            Assert.Equal(doc.PageCount, pages.Where(p => p.ExtractText().Length >= 0).Count());
            Assert.Throws<ArgumentOutOfRangeException>(() => pages[doc.PageCount]);
        }

        [Fact]
        public void test_pages_view_keeps_its_count_after_dispose_and_its_pages_refuse_to_read()
        {
            var doc = PdfDocument.Open(ThreePages());
            var count = doc.PageCount;
            var pages = doc.Pages;
            doc.Dispose();
            // The view is a snapshot of the page list, as the array it replaced was.
            Assert.Equal(count, pages.Count);
            Assert.Equal(count, pages.Count());
            Assert.Equal(count - 1, pages[count - 1].Index);
            Assert.Throws<ObjectDisposedException>(() => pages[0].ExtractText());
            Assert.Throws<ObjectDisposedException>(() => doc.Pages);
        }

        [Fact]
        public void test_open_from_an_array_segment_reads_the_slice()
        {
            var bytes = ThreePages();
            var padded = new byte[bytes.Length + 16];
            Buffer.BlockCopy(bytes, 0, padded, 8, bytes.Length);
            using var doc = PdfDocument.Open(new ArraySegment<byte>(padded, 8, bytes.Length));
            using var whole = PdfDocument.Open(bytes);
            Assert.Equal(whole.PageCount, doc.PageCount);
            Assert.Throws<ArgumentException>(() => PdfDocument.Open(new ArraySegment<byte>(padded, 0, 0)));
        }

        [Fact]
        public void test_editor_save_writes_after_releasing_the_editor()
        {
            using var editor = DocumentEditor.OpenFromBytes(ThreePages());
            var expected = editor.SaveToBytes();
            // A writer whose consumer reads the editor from another thread, as a pipe
            // reader under backpressure would: it must not wait on a held editor.
            var stream = new CallbackStream(() => Task.Run(() => editor.PageCount).Wait(TimeSpan.FromSeconds(10)));
            editor.SaveToStream(stream);
            Assert.True(stream.AllCallbacksCompleted);
            Assert.Equal(expected, stream.Written.ToArray());

            var writer = new CallbackBufferWriter(() => Task.Run(() => editor.PageCount).Wait(TimeSpan.FromSeconds(10)));
            Assert.Equal(expected.Length, editor.SaveTo(writer));
            Assert.True(writer.AllCallbacksCompleted);
        }

        [Fact]
        public async Task test_disposing_during_a_page_stream_ends_it_with_object_disposed_only()
        {
            for (var round = 0; round < 10; round++)
            {
                var doc = PdfDocument.Open(ThreePages());
                var reading = Task.Run(async () =>
                {
                    var n = 0;
                    await foreach (var _ in doc.ExtractTextPagesAsync())
                        n++;
                    return n;
                });
                await Task.Delay(round);
                doc.Dispose();
                try
                {
                    var n = await reading;
                    Assert.InRange(n, 0, 3);
                }
                catch (ObjectDisposedException)
                {
                }
            }
        }

        private sealed class CallbackStream : Stream
        {
            private readonly Func<bool> _callback;
            public MemoryStream Written { get; } = new();
            public bool AllCallbacksCompleted { get; private set; } = true;

            public CallbackStream(Func<bool> callback) => _callback = callback;

            public override void Write(byte[] buffer, int offset, int count) =>
                Write(new ReadOnlySpan<byte>(buffer, offset, count));

            public override void Write(ReadOnlySpan<byte> buffer)
            {
                AllCallbacksCompleted &= _callback();
                Written.Write(buffer);
            }

            public override bool CanRead => false;
            public override bool CanSeek => false;
            public override bool CanWrite => true;
            public override long Length => Written.Length;
            public override long Position { get => Written.Position; set => throw new NotSupportedException(); }
            public override void Flush() { }
            public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
            public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
            public override void SetLength(long value) => throw new NotSupportedException();
        }

        private sealed class CallbackBufferWriter : IBufferWriter<byte>
        {
            private readonly Func<bool> _callback;
            private readonly ArrayBufferWriter<byte> _inner = new();
            public bool AllCallbacksCompleted { get; private set; } = true;

            public CallbackBufferWriter(Func<bool> callback) => _callback = callback;

            public void Advance(int count)
            {
                AllCallbacksCompleted &= _callback();
                _inner.Advance(count);
            }

            public Memory<byte> GetMemory(int sizeHint = 0) => _inner.GetMemory(sizeHint);
            public Span<byte> GetSpan(int sizeHint = 0) => _inner.GetSpan(sizeHint);
        }

        [Fact]
        public void test_open_from_read_only_memory_reads_the_same_document()
        {
            var bytes = ThreePages();
            using var fromArray = PdfDocument.Open(bytes);
            using var fromMemory = PdfDocument.Open(new ReadOnlyMemory<byte>(bytes));
            Assert.Equal(fromArray.PageCount, fromMemory.PageCount);
            Assert.Equal(fromArray.ExtractText(0), fromMemory.ExtractText(0));
            Assert.Throws<ArgumentException>(() => PdfDocument.Open(ReadOnlyMemory<byte>.Empty));
        }

        [Fact]
        public void test_saving_a_pdf_into_a_buffer_writer_writes_the_saved_bytes()
        {
            using var pdf = Pdf.FromMarkdown("# Buffer\n\nwriter");
            var expected = pdf.SaveToBytes();
            var writer = new ArrayBufferWriter<byte>();
            Assert.Equal(expected.Length, pdf.SaveTo(writer));
            Assert.Equal(expected, writer.WrittenSpan.ToArray());

            using var stream = new MemoryStream();
            pdf.SaveToStream(stream);
            Assert.Equal(expected, stream.ToArray());
        }

        [Fact]
        public void test_saving_an_editor_into_a_buffer_writer_writes_the_saved_bytes()
        {
            using var editor = DocumentEditor.OpenFromBytes(ThreePages());
            var expected = editor.SaveToBytes();
            var writer = new ArrayBufferWriter<byte>();
            Assert.Equal(expected.Length, editor.SaveTo(writer));
            using var reopened = PdfDocument.Open(writer.WrittenMemory);
            Assert.True(reopened.PageCount >= 2);
        }

        private static async Task<int> CountAsync<T>(IAsyncEnumerable<T> items)
        {
            var n = 0;
            await foreach (var _ in items.ConfigureAwait(false))
                n++;
            return n;
        }
    }
}
