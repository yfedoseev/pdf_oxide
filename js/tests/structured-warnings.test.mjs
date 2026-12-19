// Structured diagnostics as native records.
//
// The C ABI hands warnings across as a JSON array because JSON is the right
// WIRE format — it is the frozen contract, and fields can be added without
// touching a C signature. It is the wrong API format: returning the string
// would push the parsing burden onto every Node application.
//
// The release-safety property is the unknown category. Rust's WarningCategory
// is #[non_exhaustive] and gains variants in minor releases, so `category` is
// typed `string` rather than a union of the known tokens. Had it been a closed
// union, a routine minor release would become a type error for consumers and
// — worse — would invite runtime code that rejects tokens it has not seen.
// `unknown warning category deserialises` is what keeps that from returning.
//
// These drive parseWarnings directly rather than a live document, so they need
// no native module and can feed a category that does not exist yet, which is
// the only way to test the property that matters.

import assert from 'node:assert/strict';
import { test } from 'node:test';

let parseWarnings, WarningCategory;
try {
  ({ parseWarnings, WarningCategory } = await import('../lib/warnings.js'));
} catch {
  // Matches the convention in the other test files: the compiled binding may
  // not be present in every checkout. `npm run build:ts` produces it.
  console.log('skip: ../lib/warnings.js not built');
}

const maybe = (name, fn) => test(name, { skip: !parseWarnings }, fn);

// The one that matters.
maybe('unknown warning category deserialises', () => {
  const got = parseWarnings(
    JSON.stringify([
      {
        category: 'a_category_from_a_future_release',
        page: 3,
        message: 'something new happened',
        spec_section: '9.9.9',
      },
    ])
  );
  assert.equal(got.length, 1);
  assert.equal(got[0].category, 'a_category_from_a_future_release');
  assert.equal(got[0].page, 3);
});

maybe('structured warnings returns records, not a string', () => {
  const got = parseWarnings(
    JSON.stringify([
      {
        category: 'spec_violation',
        page: 0,
        message: 'SPEC VIOLATION: No newline after stream keyword',
        spec_section: '7.3.8.1',
      },
    ])
  );
  assert.ok(Array.isArray(got));
  assert.equal(typeof got[0], 'object');
  assert.equal(got[0].category, WarningCategory.SpecViolation);
  assert.equal(got[0].page, 0);
  assert.equal(got[0].specSection, '7.3.8.1');
});

// snake_case on the wire, camelCase in the API. A structural cast would leave
// `spec_section` on the record and `specSection` undefined.
maybe('the wire field spec_section is exposed as specSection', () => {
  const [w] = parseWarnings(
    JSON.stringify([{ category: 'font', page: 1, message: 'm', spec_section: '9.6.6' }])
  );
  assert.equal(w.specSection, '9.6.6');
  assert.equal(w.spec_section, undefined);
});

// A document-scoped warning has no page. null and 0 are different answers.
maybe('a document-scoped warning has no page', () => {
  const [w] = parseWarnings(
    JSON.stringify([
      {
        category: 'xref_recovery',
        page: null,
        message: 'Xref table corrupt; reconstructing',
        spec_section: null,
      },
    ])
  );
  assert.equal(w.page, null);
  assert.equal(w.specSection, null);
});

// Every "nothing to report" shape is an empty array and not a throw.
maybe('no warnings is not an error', () => {
  for (const raw of ['', '[]', 'null']) {
    assert.deepEqual(parseWarnings(raw), [], `for ${JSON.stringify(raw)}`);
  }
});

// Forward compatibility in the other direction: new FIELDS are ignored, and
// they do not leak onto the record.
maybe('unknown fields are ignored', () => {
  const [w] = parseWarnings(
    JSON.stringify([
      {
        category: 'font',
        page: 1,
        message: 'm',
        spec_section: null,
        severity: 'advisory',
        introduced_in: '0.4.0',
      },
    ])
  );
  assert.equal(w.category, 'font');
  assert.equal(w.severity, undefined);
  assert.deepEqual(Object.keys(w).sort(), ['category', 'message', 'page', 'specSection']);
});

// Malformed input is a real error. Without this, every permissive case above
// could be satisfied by a parse that never fails and returns nothing.
maybe('malformed payload throws', () => {
  assert.throws(() => parseWarnings('[{"category":'), SyntaxError);
  assert.throws(() => parseWarnings('{"category":"font"}'), TypeError);
});

maybe('multiple warnings keep order and pages', () => {
  const got = parseWarnings(
    JSON.stringify([
      { category: 'type3_font', page: 0, message: 'a', spec_section: null },
      { category: 'encryption', page: 2, message: 'b', spec_section: null },
      { category: 'font', page: null, message: 'c', spec_section: null },
    ])
  );
  assert.deepEqual(
    got.map((w) => w.message),
    ['a', 'b', 'c']
  );
  assert.equal(got[1].page, 2);
  assert.equal(got[2].page, null);
});
