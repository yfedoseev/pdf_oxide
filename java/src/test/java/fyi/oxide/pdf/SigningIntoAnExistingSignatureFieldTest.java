/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import fyi.oxide.pdf.exception.PdfException;
import fyi.oxide.pdf.signature.SignatureVerdict;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * A document prepared for signing is signed into its own empty signature
 * field by name; a field the document does not have throws.
 */
class SigningIntoAnExistingSignatureFieldTest {

    private static byte[] pdfBytes;
    private static byte[] p12Bytes;

    @BeforeAll
    static void load() throws Exception {
        Path fixtures = Paths.get("..")
                .resolve("tests")
                .resolve("fixtures")
                .toAbsolutePath()
                .normalize();
        pdfBytes = Files.readAllBytes(fixtures.resolve("empty_signature_field.pdf"));
        p12Bytes = Files.readAllBytes(fixtures.resolve("test_signing.p12"));
    }

    @Test
    void signingIntoTheNamedFieldRoundTrips() {
        PdfSigner signer = PdfSigner.fromPkcs12(p12Bytes, "testpass");
        byte[] signed = signer.signIntoField(pdfBytes, "Approval", "Approved", null);
        assertThat(signed.length).isGreaterThan(pdfBytes.length);
        try (PdfDocument doc = PdfDocument.open(signed)) {
            assertThat(doc.pageCount()).isEqualTo(1);
        }
        assertThat(PdfSigner.verifyAll(signed)).isEqualTo(SignatureVerdict.INTACT);
    }

    @Test
    void signingIntoAFieldTheDocumentDoesNotHaveThrows() {
        PdfSigner signer = PdfSigner.fromPkcs12(p12Bytes, "testpass");
        assertThatThrownBy(() -> signer.signIntoField(pdfBytes, "Missing")).isInstanceOf(PdfException.class);
    }
}
