using System;
using PdfOxide.Exceptions;
using PdfOxide.Internal;

namespace PdfOxide.Core
{
    /// <summary>
    /// OCR engine backed by PaddleOCR ONNX models.
    ///
    /// The native library must be built with the <c>ocr</c> feature on
    /// for this type to succeed — otherwise every method surfaces
    /// <see cref="UnsupportedFeatureException"/>.
    /// </summary>
    /// <remarks>
    /// Engines are reusable: load once, call
    /// <see cref="ExtractText(PdfDocument, int)"/> for each page.
    /// Dispose to release native model memory.
    /// </remarks>
    public sealed class OcrEngine : IDisposable
    {
        private readonly object _gate = new();
        private IntPtr _handle;
        private bool _disposed;

        private OcrEngine(IntPtr handle)
        {
            _handle = handle;
        }

        /// <summary>
        /// Load detection + recognition ONNX models from disk.
        /// </summary>
        /// <param name="detectionModelPath">Path to the detection .onnx file.</param>
        /// <param name="recognitionModelPath">Path to the recognition .onnx file.</param>
        /// <param name="dictionaryPath">Path to the character dictionary (ppocr_keys_v1.txt).</param>
        public static OcrEngine Load(string detectionModelPath, string recognitionModelPath, string dictionaryPath)
        {
            ArgumentNullException.ThrowIfNull(detectionModelPath);
            ArgumentNullException.ThrowIfNull(recognitionModelPath);
            ArgumentNullException.ThrowIfNull(dictionaryPath);

            var handle = NativeMethods.pdf_ocr_engine_create(
                detectionModelPath,
                recognitionModelPath,
                dictionaryPath,
                out int err);
            if (handle == IntPtr.Zero)
            {
                ExceptionMapper.ThrowIfError(err);
                throw new PdfException("pdf_ocr_engine_create returned null with no error code");
            }
            return new OcrEngine(handle);
        }

        /// <summary>
        /// Classify a page as scanned-text-needs-OCR vs already-has-text.
        /// Does not require an <see cref="OcrEngine"/> instance.
        /// </summary>
        public static bool PageNeedsOcr(PdfDocument document, int pageIndex)
        {
            ArgumentNullException.ThrowIfNull(document);
            // NativeHandle variant: wrap the IntPtr through the document's
            // internal NativeHandle by calling the NativeHandle-typed
            // P/Invoke directly through a lightweight scope.
            int err = 0;
            var needsOcr = document.WithExclusiveNativeHandle(
                handle => NativeMethods.OcrPageNeedsOcrByPtr(handle, pageIndex, out err));
            ExceptionMapper.ThrowIfError(err);
            return needsOcr;
        }

        /// <summary>
        /// Run OCR on one page and return the recognised text.
        /// </summary>
        public string ExtractText(PdfDocument document, int pageIndex)
        {
            ArgumentNullException.ThrowIfNull(document);
            // The gate keeps Dispose from freeing the models under a running call; the
            // document's own handle is held by the SafeHandle for the length of it.
            lock (_gate)
            {
                ThrowIfDisposed();
                int err = 0;
                var ptr = document.WithExclusiveNativeHandle(
                    handle => NativeMethods.OcrExtractTextByPtr(handle, pageIndex, _handle, out err));
                ExceptionMapper.ThrowIfError(err);
                if (ptr == IntPtr.Zero) return string.Empty;
                try { return StringMarshaler.PtrToString(ptr); }
                finally { NativeMethods.FreeString(ptr); }
            }
        }

        /// <summary>Runs OCR on a page on a thread-pool thread.</summary>
        /// <remarks>
        /// Offloads <see cref="ExtractText(PdfDocument, int)"/>: the call holds this engine
        /// and the document's lock exclusively for its whole length. The token is checked
        /// before the native call starts only; OCR that has begun runs to completion.
        /// </remarks>
        /// <param name="document">The document to read.</param>
        /// <param name="pageIndex">The page index (0-based).</param>
        /// <param name="cancellationToken">Refuses the call before it starts.</param>
        /// <returns>The recognised text.</returns>
        public System.Threading.Tasks.Task<string> ExtractTextAsync(
            PdfDocument document, int pageIndex, System.Threading.CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(document);
            return System.Threading.Tasks.Task.Run(() =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                return ExtractText(document, pageIndex);
            }, cancellationToken);
        }

        /// <summary>Frees the models if <see cref="Dispose"/> was never called.</summary>
        ~OcrEngine() => Dispose();

        /// <inheritdoc />
        public void Dispose()
        {
            GC.SuppressFinalize(this);
            lock (_gate)
            {
                if (_disposed) return;
                if (_handle != IntPtr.Zero)
                {
                    NativeMethods.pdf_ocr_engine_free(_handle);
                    _handle = IntPtr.Zero;
                }
                _disposed = true;
            }
        }

        private void ThrowIfDisposed()
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
        }
    }
}
