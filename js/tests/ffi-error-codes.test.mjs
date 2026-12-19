// The C ABI's error codes map to the matching exception class.
//
// The codes are `ERR_*` in src/ffi.rs: 1 invalid argument, 2 I/O, 3 parse,
// 4 extraction, 5 internal, 6 invalid page, 7 search, 8 unsupported. This
// table was shifted by one against them, so a bad argument surfaced as an
// IoException and an I/O failure as a ParseException.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  InvalidParameter,
  IoException,
  mapFfiErrorCode,
  ParseException,
  SearchException,
  UnsupportedFeatureException,
} from '../lib/errors.js';

test('each C ABI error code maps to its own exception class', () => {
  assert.ok(mapFfiErrorCode(1) instanceof InvalidParameter);
  assert.ok(mapFfiErrorCode(2) instanceof IoException);
  assert.ok(mapFfiErrorCode(3) instanceof ParseException);
  assert.ok(mapFfiErrorCode(6) instanceof InvalidParameter);
  assert.ok(mapFfiErrorCode(7) instanceof SearchException);
  assert.ok(mapFfiErrorCode(8) instanceof UnsupportedFeatureException);
});
