// The editor options a save of a signed or certified document depends on are
// reachable from Node. Their behaviour is tested in Rust; this checks the
// surface only.

import assert from 'node:assert/strict';
import { test } from 'node:test';

let DocumentEditor;
try {
  ({ DocumentEditor } = await import('../lib/index.js'));
} catch {
  // library not built — the test is skipped
}

test('DocumentEditor exposes the signature save options', { skip: !DocumentEditor }, () => {
  assert.equal(typeof DocumentEditor.prototype.allowInvalidatingSignatures, 'function');
  assert.equal(typeof DocumentEditor.prototype.allowChangesCertificationForbids, 'function');
});
