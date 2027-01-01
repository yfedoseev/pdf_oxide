<?php

/*
 * Copyright 2025-2027 Yury Fedoseev and pdf_oxide contributors.
 * Licensed under MIT OR Apache-2.0.
 */

declare(strict_types=1);

namespace PdfOxide;

/**
 * What the checks that need no trust store say of every signature in a file
 * taken together. None of them is trust: no certificate chain is validated, so
 * {@see self::INTACT} says the file is as the signers left it, not who they are.
 *
 * Plain string constants, not an enum, like {@see PdfWarning}: the library may
 * add a verdict in a minor release.
 */
final class SignatureVerdict
{
    /** The file carries no signature: there is nothing to verify. */
    public const NO_SIGNATURES = 'no_signatures';
    /** Every signature holds and the latest covers the whole file. */
    public const INTACT = 'intact';
    /** Every signature holds for its revision; the file grew after the latest. */
    public const MODIFIED = 'modified';
    /** A signature does not hold, or a certification was broken. */
    public const INVALID = 'invalid';
}
