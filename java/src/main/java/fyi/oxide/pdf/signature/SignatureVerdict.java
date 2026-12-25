/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */
package fyi.oxide.pdf.signature;

/**
 * What the checks that need no trust store say of every signature in a file
 * taken together. None of them is trust: no certificate chain is validated, so
 * {@link #INTACT} says the file is as the signers left it, not who they are.
 */
public enum SignatureVerdict {
    /** The file carries no signature: there is nothing to verify. */
    NO_SIGNATURES,
    /** Every signature is self-consistent and the latest covers the whole file. */
    INTACT,
    /** Every signature holds for the revision it covers; the file grew after the latest. */
    MODIFIED,
    /** At least one signature does not hold, or a certification was broken. */
    INVALID,
    /** No signature failed, but at least one could not be checked. */
    UNKNOWN
}
