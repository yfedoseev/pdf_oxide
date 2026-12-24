using PdfOxide.Core;
using PdfOxide.Exceptions;
using PdfOxide.Internal;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// Disposing a document, an editor or a created PDF frees its native object, once:
    /// the handle an import returned had no free function, so nothing was ever freed.
    /// (Counted through the internal release counter; run alone so other tests do not
    /// move it.)
    /// </summary>
    [Collection("NativeMemory")]
    public class DisposeFreesTheNativeObjectTests
    {
        /// <summary>
        /// The release count after every object earlier tests left for the finalizer
        /// has been freed, so that this test's frees are the only ones counted.
        /// </summary>
        private static long SettledReleases()
        {
            System.GC.Collect();
            System.GC.WaitForPendingFinalizers();
            System.GC.Collect();
            return ReleasesForTests.ReleasedCount;
        }

        private static byte[] SamplePdf()
        {
            using var pdf = Pdf.FromText("Freed once");
            return pdf.SaveToBytes();
        }

        [Fact]
        public void DisposingADocumentFreesItOnce()
        {
            var bytes = SamplePdf();
            long before = SettledReleases();
            var doc = PdfDocument.Open(bytes);
            doc.Dispose();
            Assert.Equal(before + 1, ReleasesForTests.ReleasedCount);
            doc.Dispose();
            Assert.Equal(before + 1, ReleasesForTests.ReleasedCount);
        }

        [Fact]
        public void DisposingAnEditorFreesItOnce()
        {
            var bytes = SamplePdf();
            long before = SettledReleases();
            var editor = DocumentEditor.OpenFromBytes(bytes);
            editor.Dispose();
            Assert.Equal(before + 1, ReleasesForTests.ReleasedCount);
        }

        [Fact]
        public void DisposingACreatedPdfFreesItOnce()
        {
            long before = SettledReleases();
            var pdf = Pdf.FromText("Created");
            pdf.Dispose();
            Assert.Equal(before + 1, ReleasesForTests.ReleasedCount);
        }

        [Fact]
        public void OpeningAndDisposingManyDocumentsFreesEachOne()
        {
            var bytes = SamplePdf();
            long before = SettledReleases();
            for (int i = 0; i < 200; i++)
            {
                using var doc = PdfDocument.Open(bytes);
                Assert.True(doc.PageCount > 0);
            }
            Assert.Equal(before + 200, ReleasesForTests.ReleasedCount);
        }

        [Fact]
        public void AHandleReleasedDuringACallFreesTheDocumentAfterIt()
        {
            var bytes = SamplePdf();
            long before = SettledReleases();
            using var doc = PdfDocument.Open(bytes);
            var handle = doc.NativeHandle;
            doc.WithExclusiveHandle(_ =>
            {
                // What the handle's finalizer does; it takes no lock of the document's.
                handle.Dispose();
                Assert.Equal(before, ReleasesForTests.ReleasedCount);
                return 0;
            });
            Assert.Equal(before + 1, ReleasesForTests.ReleasedCount);
            // The lock was let go though the handle is gone: a later call throws, not hangs.
            Assert.Throws<System.ObjectDisposedException>(() => doc.PageCount);
            Assert.Throws<System.ObjectDisposedException>(() => doc.WithExclusiveHandle(_ => 0));
        }

        [Fact]
        public void DisposingACertificateFreesItOnce()
        {
            Certificate cert;
            try
            {
                cert = Certificate.Load(CertificateTests.TestCertificateDer());
            }
            catch (UnsupportedFeatureException)
            {
                return; // built without signatures
            }
            long before = SettledReleases();
            cert.Dispose();
            Assert.Equal(before + 1, ReleasesForTests.ReleasedCount);
        }
    }
}
