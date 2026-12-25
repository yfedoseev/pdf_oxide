/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf;

import fyi.oxide.pdf.internal.NativeLoader;
import fyi.oxide.pdf.signature.SignatureLevel;
import java.nio.file.Path;
import java.util.Objects;

/**
 * PAdES B-B / B-T / B-LT digital-signature signer + verifier
 * (v0.3.50).
 *
 * <p>Thread-safe after construction: multiple threads can call
 * {@link #sign(byte[], fyi.oxide.pdf.signature.SignOptions)} or
 * {@link #verify(byte[])} concurrently on the same {@code PdfSigner}
 * instance — the underlying key material is reference-counted on the
 * Rust side, and each call takes its own input PDF.
 *
 * <p>Signing routes through the v0.3.50 crypto-governance policy
 * ({@link PdfPolicy}) — bypassing the policy is impossible.
 *
 */
public final class PdfSigner {

    static {
        NativeLoader.ensureLoaded();
    }

    /** Constructed instance state — PKCS#12 bytes + password, retained for sign() calls. */
    private final byte[] keystoreBytes;

    private final String password;

    private PdfSigner(byte[] keystoreBytes, String password) {
        this.keystoreBytes = keystoreBytes;
        this.password = password;
    }

    /** Load credentials from a PKCS#12 file. */
    public static PdfSigner fromPkcs12(Path keystore, String password) {
        Objects.requireNonNull(keystore, "keystore");
        Objects.requireNonNull(password, "password");
        try {
            byte[] bytes = java.nio.file.Files.readAllBytes(keystore);
            return new PdfSigner(bytes, password);
        } catch (java.io.IOException e) {
            throw new fyi.oxide.pdf.exception.PdfIoException(
                    "Failed to read PKCS#12: " + keystore + ": " + e.getMessage(), e);
        }
    }

    /** Load credentials from PKCS#12 bytes. */
    public static PdfSigner fromPkcs12(byte[] keystoreBytes, String password) {
        Objects.requireNonNull(keystoreBytes, "keystoreBytes");
        Objects.requireNonNull(password, "password");
        return new PdfSigner(keystoreBytes.clone(), password);
    }

    /**
     * Sign a PDF at the requested PAdES baseline level.
     *
     * <p>B-T / B-LT require a non-null {@code tsaUrl} in
     * {@code opts} (RFC 3161 TSA endpoint such as
     * {@code http://timestamp.example.com}). B-B does not need a TSA.
     *
     * <p>Requires the {@code pdf_oxide_jni} library to be built with
     * the {@code signatures} feature (and {@code tsa-client} for B-T/B-LT).
     *
     * @return the signed PDF bytes.
     */
    public byte[] sign(byte[] pdf, fyi.oxide.pdf.signature.SignOptions opts) {
        Objects.requireNonNull(pdf, "pdf");
        Objects.requireNonNull(opts, "opts");
        String tsaUrl = opts.tsaUrl().orElse(null);
        if (opts.level() != SignatureLevel.B_B && tsaUrl == null) {
            throw new IllegalArgumentException("PAdES " + opts.level() + " requires opts.tsaUrl() to be set");
        }
        return nativeSign(pdf, keystoreBytes, password, opts.level().ordinal(), tsaUrl);
    }

    /**
     * Sign a PDF into its existing, empty signature field named
     * {@code fieldName} (the field's fully qualified name: its ancestors'
     * names and its own, joined by periods). The field's seed values
     * ({@code /SV}) are checked and its lock ({@code /Lock}) recorded. A
     * field the document does not have, one that is not a signature field or
     * one already signed throws; the signature never goes into a new field
     * instead.
     *
     * @param reason the signing reason, or {@code null} to omit it
     * @param location the signing location, or {@code null} to omit it
     * @return the signed PDF bytes.
     */
    public byte[] signIntoField(byte[] pdf, String fieldName, String reason, String location) {
        Objects.requireNonNull(pdf, "pdf");
        Objects.requireNonNull(fieldName, "fieldName");
        if (fieldName.isEmpty()) {
            throw new IllegalArgumentException("fieldName must not be empty");
        }
        return nativeSignIntoField(pdf, keystoreBytes, password, fieldName, reason, location);
    }

    /** {@link #signIntoField(byte[], String, String, String)} with no reason or location. */
    public byte[] signIntoField(byte[] pdf, String fieldName) {
        return signIntoField(pdf, fieldName, null, null);
    }

    /**
     * Whether every signature of the PDF holds over its bytes and the latest
     * covers the whole file. {@code false} for a file with no signature, one
     * changed after its latest signature, one with a signature that does not
     * hold, and one whose signatures could not all be checked: a result that
     * is not a verification is never {@code true}. No certificate chain is
     * validated; see {@link #verifyAll(byte[])} for the distinction.
     */
    public boolean verify(byte[] pdf) {
        return verifyAll(pdf) == fyi.oxide.pdf.signature.SignatureVerdict.INTACT;
    }

    /**
     * What the checks that need no trust store say of every signature in the
     * PDF taken together. Requires {@code pdf_oxide_jni} built with the
     * {@code signatures} feature; without it this throws
     * {@link fyi.oxide.pdf.exception.PdfUnsupportedException}.
     */
    public static fyi.oxide.pdf.signature.SignatureVerdict verifyAll(byte[] pdf) {
        Objects.requireNonNull(pdf, "pdf");
        switch (nativeVerifyAllSignatures(pdf)) {
            case 1:
                return fyi.oxide.pdf.signature.SignatureVerdict.INTACT;
            case 2:
                return fyi.oxide.pdf.signature.SignatureVerdict.MODIFIED;
            case 0:
                return fyi.oxide.pdf.signature.SignatureVerdict.INVALID;
            case -1:
                return fyi.oxide.pdf.signature.SignatureVerdict.NO_SIGNATURES;
            default:
                return fyi.oxide.pdf.signature.SignatureVerdict.UNKNOWN;
        }
    }

    private static native int nativeVerifyAllSignatures(byte[] pdf);

    private static native byte[] nativeSignBB(byte[] pdf, byte[] pkcs12, String password);

    private static native byte[] nativeSignIntoField(
            byte[] pdf, byte[] pkcs12, String password, String fieldName, String reason, String location);

    private static native byte[] nativeSign(
            byte[] pdf, byte[] pkcs12, String password, int levelOrdinal, String tsaUrl);

    /**
     * Classify the PAdES baseline level of the highest-baseline
     * signature in the PDF. Returns {@link SignatureLevel#B_B},
     * {@link SignatureLevel#B_T}, or {@link SignatureLevel#B_LT}.
     *
     * <p>Requires the {@code pdf_oxide_jni} library to be built with
     * the {@code signatures} feature (or {@code full}). On a build
     * without that feature this throws
     * {@link fyi.oxide.pdf.exception.PdfUnsupportedException}.
     *
     * @throws IllegalStateException if the PDF contains no signatures.
     */
    public static SignatureLevel classifyLevel(byte[] pdf) {
        java.util.Objects.requireNonNull(pdf, "pdf");
        int ordinal = nativeClassifyPdfLevel(pdf);
        if (ordinal < 0) {
            throw new IllegalStateException("PDF contains no signatures to classify");
        }
        return SignatureLevel.values()[ordinal];
    }

    private static native int nativeClassifyPdfLevel(byte[] pdf);
}
