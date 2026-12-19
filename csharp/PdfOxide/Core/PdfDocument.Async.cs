using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;

namespace PdfOxide.Core
{
    // The async surface of PdfDocument.
    //
    // Every async member offloads a blocking native call: it runs on a thread-pool
    // thread for the whole call (Task.Run), never on the caller's thread. The library
    // has no cancellation of its own, so a token is observed before each native call
    // starts: a whole-document call checks it once, a page stream checks it before
    // every page. A native call that has started runs to completion.
    //
    // The handle rules are the synchronous ones: each native call takes the
    // document's lock for the length of that call (reads share it, Dispose takes it
    // exclusively). A page stream takes the lock per page, not across its awaits, so
    // disposing the document between two pages ends the stream with
    // ObjectDisposedException instead of waiting for the consumer.
    //
    // The library code never captures the caller's synchronization context: every
    // await below is ConfigureAwait(false).
    public sealed partial class PdfDocument
    {
        /// <summary>Extracts the text of every page, one page at a time.</summary>
        /// <remarks>
        /// Each page's native call runs on a thread-pool thread and holds the document's
        /// read lock for that page only. The token is checked before every page, so
        /// cancelling stops the stream before the next page; a page already being read
        /// finishes first. Also honours a token passed through
        /// <c>WithCancellation</c>.
        /// </remarks>
        /// <param name="cancellationToken">Stops the stream before the next page.</param>
        /// <returns>The text of each page, in page order.</returns>
        /// <exception cref="ObjectDisposedException">The document is disposed before or during the stream.</exception>
        /// <exception cref="OperationCanceledException">The token was cancelled.</exception>
        public IAsyncEnumerable<string> ExtractTextPagesAsync(CancellationToken cancellationToken = default) =>
            StreamPagesAsync(ExtractText, cancellationToken);

        /// <summary>Converts every page to Markdown, one page at a time.</summary>
        /// <remarks>As <see cref="ExtractTextPagesAsync"/>.</remarks>
        /// <param name="cancellationToken">Stops the stream before the next page.</param>
        /// <returns>The Markdown of each page, in page order.</returns>
        public IAsyncEnumerable<string> ToMarkdownPagesAsync(CancellationToken cancellationToken = default) =>
            StreamPagesAsync(ToMarkdown, cancellationToken);

        /// <summary>Converts every page to HTML, one page at a time.</summary>
        /// <remarks>As <see cref="ExtractTextPagesAsync"/>.</remarks>
        /// <param name="cancellationToken">Stops the stream before the next page.</param>
        /// <returns>The HTML of each page, in page order.</returns>
        public IAsyncEnumerable<string> ToHtmlPagesAsync(CancellationToken cancellationToken = default) =>
            StreamPagesAsync(ToHtml, cancellationToken);

        /// <summary>Converts every page to plain text, one page at a time.</summary>
        /// <remarks>As <see cref="ExtractTextPagesAsync"/>.</remarks>
        /// <param name="cancellationToken">Stops the stream before the next page.</param>
        /// <returns>The plain text of each page, in page order.</returns>
        public IAsyncEnumerable<string> ToPlainTextPagesAsync(CancellationToken cancellationToken = default) =>
            StreamPagesAsync(ToPlainText, cancellationToken);

        /// <summary>Searches every page for <paramref name="text"/>, yielding matches page by page.</summary>
        /// <remarks>
        /// Each page is searched by <see cref="SearchPage"/> on a thread-pool thread under
        /// the document's read lock for that page; its matches are yielded before the next
        /// page is searched. The token is checked before every page.
        /// </remarks>
        /// <param name="text">The text to find.</param>
        /// <param name="caseSensitive">Whether case must match.</param>
        /// <param name="cancellationToken">Stops the search before the next page.</param>
        /// <returns>Each match with its page index and bounding box, in page order.</returns>
        /// <exception cref="ArgumentNullException"><paramref name="text"/> is null.</exception>
        public IAsyncEnumerable<(int Page, string Text, float X, float Y, float W, float H)> SearchAllAsync(
            string text, bool caseSensitive = false, CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(text);
            return SearchPagesAsync(text, caseSensitive, cancellationToken);
        }

        /// <summary>Converts a page to Markdown on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="ToMarkdown(int)"/>; the token is checked before the
        /// native call starts only, and a call that has begun runs to completion.</remarks>
        public Task<string> ToMarkdownAsync(int pageIndex, CancellationToken cancellationToken = default) =>
            Offload(() => ToMarkdown(pageIndex), cancellationToken);

        /// <summary>Converts a page to HTML on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="ToHtml(int)"/>; the token is checked before the
        /// native call starts only, and a call that has begun runs to completion.</remarks>
        public Task<string> ToHtmlAsync(int pageIndex, CancellationToken cancellationToken = default) =>
            Offload(() => ToHtml(pageIndex), cancellationToken);

        /// <summary>Converts a page to plain text on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="ToPlainText(int)"/>; the token is checked before the
        /// native call starts only, and a call that has begun runs to completion.</remarks>
        public Task<string> ToPlainTextAsync(int pageIndex, CancellationToken cancellationToken = default) =>
            Offload(() => ToPlainText(pageIndex), cancellationToken);

        /// <summary>Converts the whole document to Markdown on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="ToMarkdownAll()"/>, which holds the document's read
        /// lock for the whole conversion. The token is checked before the native
        /// call starts only; for cancellation between pages use
        /// <see cref="ToMarkdownPagesAsync"/>.</remarks>
        public Task<string> ToMarkdownAllAsync(CancellationToken cancellationToken = default) =>
            Offload(ToMarkdownAll, cancellationToken);

        /// <summary>Converts the whole document to HTML on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="ToHtmlAll()"/>. The token is checked before the native
        /// call starts only; for cancellation between pages use <see cref="ToHtmlPagesAsync"/>.</remarks>
        public Task<string> ToHtmlAllAsync(CancellationToken cancellationToken = default) =>
            Offload(ToHtmlAll, cancellationToken);

        /// <summary>Converts the whole document to plain text on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="ToPlainTextAll()"/>. The token is checked before the
        /// native call starts only; for cancellation between pages use
        /// <see cref="ToPlainTextPagesAsync"/>.</remarks>
        public Task<string> ToPlainTextAllAsync(CancellationToken cancellationToken = default) =>
            Offload(ToPlainTextAll, cancellationToken);

        /// <summary>Extracts the text of the whole document on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="ExtractAllText()"/>. The token is checked before the
        /// native call starts only; for cancellation between pages use
        /// <see cref="ExtractTextPagesAsync"/>.</remarks>
        public Task<string> ExtractAllTextAsync(CancellationToken cancellationToken = default) =>
            Offload(ExtractAllText, cancellationToken);

        /// <summary>Renders a page to encoded image bytes on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="RenderPage(int, RenderImageFormat)"/>; the token is
        /// checked before the native call starts only.</remarks>
        public Task<byte[]> RenderPageAsync(int pageIndex, RenderImageFormat format = RenderImageFormat.Png,
            CancellationToken cancellationToken = default) =>
            Offload(() => RenderPage(pageIndex, format), cancellationToken);

        /// <summary>Renders a page with <paramref name="options"/> on a thread-pool thread.</summary>
        /// <remarks>Offloads <see cref="RenderPage(int, RenderOptions)"/>; the options are
        /// checked on the caller's thread, the token before the native call starts only.</remarks>
        /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
        public Task<byte[]> RenderPageAsync(int pageIndex, RenderOptions options,
            CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(options);
            return Offload(() => RenderPage(pageIndex, options), cancellationToken);
        }

        // Runs one blocking native call on a thread-pool thread, refusing a token that
        // is already cancelled before the call starts.
        private static Task<T> Offload<T>(Func<T> body, CancellationToken cancellationToken) =>
            Task.Run(() =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                return body();
            }, cancellationToken);

        private async IAsyncEnumerable<string> StreamPagesAsync(
            Func<int, string> read, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var count = await Offload(() => PageCount, cancellationToken).ConfigureAwait(false);
            for (var page = 0; page < count; page++)
            {
                var index = page;
                yield return await Offload(() => read(index), cancellationToken).ConfigureAwait(false);
            }
        }

        private async IAsyncEnumerable<(int Page, string Text, float X, float Y, float W, float H)> SearchPagesAsync(
            string text, bool caseSensitive, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var count = await Offload(() => PageCount, cancellationToken).ConfigureAwait(false);
            for (var page = 0; page < count; page++)
            {
                var index = page;
                var hits = await Offload(() => SearchPage(index, text, caseSensitive), cancellationToken)
                    .ConfigureAwait(false);
                foreach (var hit in hits)
                    yield return hit;
            }
        }
    }
}
