// Run with node --test tests/test_capture.cjs. Exercise the actual bookmark code.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const ui = fs.readFileSync(path.join(__dirname, '../app/src/ui.html'), 'utf8');
const code = ui.slice(ui.indexOf('function captureHistory()'), ui.indexOf('async function captureChat()'));
const capture = vm.runInNewContext(code + '\ncaptureHistory');
function row(key, ...roles) {
  return {key, messages: roles.map(role => ({
    id: role + '/' + key, message: {author: {role}, content: {parts: [role + ' ' + key]}},
  }))};
}

test('sparse windows and late answers merge without moving or duplicating earlier messages', () => {
  const h = capture();
  assert.ok(h.observe([row('a', 'user'), row('c', 'assistant')]));
  assert.ok(h.observe([row('a', 'assistant'), row('b'), row('c', 'user')]));
  assert.ok(h.observe([row('b', 'assistant', 'user')]));
  assert.deepEqual(Array.from(h.messages(), m => m.id),
    ['user/a', 'assistant/a', 'user/b', 'assistant/b', 'user/c', 'assistant/c']);
});

test('a contradictory repaint is discarded, and disconnected windows require a bridge', () => {
  const h = capture();
  h.observe([row('a', 'user'), row('b', 'assistant')]);
  h.observe([row('c', 'user'), row('d', 'assistant')]);
  assert.equal(h.messages(), undefined);
  assert.equal(h.observe([row('b'), row('transient'), row('a')]), false);
  assert.ok(h.observe([row('b'), row('c')]));
  assert.deepEqual(Array.from(h.messages(), m => m.id), ['user/a', 'assistant/b', 'user/c', 'assistant/d']);
});
