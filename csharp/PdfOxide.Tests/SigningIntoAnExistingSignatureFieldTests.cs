using System;
using System.IO;
using PdfOxide.Core;
using PdfOxide.Exceptions;
using Xunit;

namespace PdfOxide.Tests
{
    /// <summary>
    /// A document prepared for signing is signed into its own empty signature
    /// field by name; a field the document does not have throws.
    /// </summary>
    public class SigningIntoAnExistingSignatureFieldTests
    {
        private const string Fixtures = "../../../../../tests/fixtures/";

        // A build without the signatures feature refuses the certificate
        // with UnsupportedFeatureException, as every feature-gated call
        // must (the bare-features job runs these tests on such a build).
        private static Certificate? LoadCert()
        {
            try
            {
                return Certificate.LoadFromPem(
                    File.ReadAllText(Fixtures + "test_signing_cert.pem"),
                    File.ReadAllText(Fixtures + "test_signing_key.pem"));
            }
            catch (UnsupportedFeatureException)
            {
                return null;
            }
        }

        [Fact]
        public void SigningIntoTheNamedFieldRoundTrips()
        {
            using var cert = LoadCert();
            if (cert is null)
                return;
            byte[] pdf = File.ReadAllBytes(Fixtures + "empty_signature_field.pdf");
            byte[] signed = cert.SignPdfBytesIntoField(pdf, "Approval", "Approved");
            using var doc = PdfDocument.Open(signed);
            Assert.Equal(1, doc.SignatureCount);
        }

        [Fact]
        public void SigningIntoAFieldTheDocumentDoesNotHaveThrows()
        {
            using var cert = LoadCert();
            if (cert is null)
                return;
            byte[] pdf = File.ReadAllBytes(Fixtures + "empty_signature_field.pdf");
            Assert.ThrowsAny<PdfException>(() => cert.SignPdfBytesIntoField(pdf, "Missing"));
        }
    }
}
