// SPDX-License-Identifier: MIT OR Apache-2.0
// Structured diagnostics as native records.

/**
 * One structured diagnostic raised while a document was parsed.
 *
 * `category` is a plain `string` and deliberately NOT a union of the known
 * tokens. The Rust `WarningCategory` it mirrors is `#[non_exhaustive]` and
 * gains variants in minor releases; typing it as a closed union would make a
 * routine minor release a type error for every consumer, and — worse — would
 * invite runtime code that rejects tokens it has not seen. Compare against
 * {@link WarningCategory} when you recognise a token, and pass anything else
 * through.
 */
export interface PdfWarning {
  /** The snake_case category token, e.g. `'spec_violation'`. Open set. */
  category: string;
  /** The 0-based page index, or `null` for a document-scoped warning (xref
   * recovery, trailer parse, and so on). `null` and `0` are different
   * answers. */
  page: number | null;
  /** Free-form message, matching the library's log output. */
  message: string;
  /** The ISO 32000-1 clause the warning references, e.g. `'7.3.8.1'`, or
   * `null` when it references none. */
  specSection: string | null;
}

/**
 * The category tokens known when this binding was generated. The set is open:
 * treat an unlisted token as valid and pass it through.
 */
export const WarningCategory = {
  SpecViolation: 'spec_violation',
  ToUnicodeMissing: 'to_unicode_missing',
  XrefRecovery: 'xref_recovery',
  OperatorCapExceeded: 'operator_cap_exceeded',
  Type3Font: 'type3_font',
  EofPremature: 'eof_premature',
  Encryption: 'encryption',
  Font: 'font',
} as const;

/** The wire shape, as the C ABI emits it (snake_case). */
interface WarningWire {
  category?: unknown;
  page?: unknown;
  message?: unknown;
  spec_section?: unknown;
}

/**
 * Parses the C ABI's JSON warning array into records.
 *
 * JSON is the right WIRE format across the ABI — it is the frozen contract and
 * lets fields be added without touching a C signature — but it is the wrong API
 * format, so the parse happens once here rather than in every caller.
 *
 * Field mapping is explicit rather than a structural cast: the wire is
 * snake_case and the API is camelCase, and an unknown field on the wire is
 * dropped rather than leaking into the record.
 */
export function parseWarnings(raw: string): PdfWarning[] {
  // Every "nothing to report" shape is an empty array, not a throw: a clean
  // document is the common case, and a caller who learns to wrap this in a
  // try/catch stops noticing the real failures.
  if (raw === '' || raw === '[]' || raw === 'null') {
    return [];
  }
  const parsed: unknown = JSON.parse(raw);
  if (!Array.isArray(parsed)) {
    throw new TypeError(`structured warnings: expected a JSON array, got ${typeof parsed}`);
  }
  return parsed.map(
    (e: WarningWire): PdfWarning => ({
      category: typeof e.category === 'string' ? e.category : '',
      page: typeof e.page === 'number' ? e.page : null,
      message: typeof e.message === 'string' ? e.message : '',
      specSection: typeof e.spec_section === 'string' ? e.spec_section : null,
    })
  );
}
