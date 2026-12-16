// The tile picker and placement rules. No browser or live sessions needed.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const source = file => fs.readFileSync(path.join(__dirname, '../app/src', file), 'utf8');
const recent = source('ui.html').split('\n').find(line => line.startsWith('const recentSessions ='));
const {tileGrid, tileLeaves, placeSession, recentSessions} = vm.runInNewContext(
  `${recent}\n${source('tiles.js')}\n({tileGrid, tileLeaves, placeSession, recentSessions})`);

test('the picker follows Recent without moving any tile or rearranging the session list', () => {
  const names = ['one', 'two', 'three', 'four', 'five', 'six'];
  const sessions = names.map((name, i) => ({name, modified: i}));
  const desk = tileGrid(2, 3, names);
  const opened = recentSessions(sessions);
  sessions[0].modified = 10;
  assert.equal(opened[0].name, 'six');
  assert.equal(recentSessions(sessions)[0].name, 'one');
  assert.deepEqual(sessions.map(s => s.name), names);
  assert.deepEqual(Array.from(tileLeaves(desk), t => t.session), names);
});

test('choosing a session twice swaps or moves its editor, even across nested splits', () => {
  const desk = {axis: 'y', items: [{session: 'one'}, tileGrid(1, 3, ['two', 'three'])]};
  const names = () => Array.from(tileLeaves(desk), t => t.session);
  placeSession(desk, 2, 'one');
  assert.deepEqual(names(), ['three', 'two', 'one', null]);
  placeSession(desk, 3, 'two');
  assert.deepEqual(names(), ['three', null, 'one', 'two']);
  placeSession(desk, 0, null);
  assert.deepEqual(names(), [null, null, 'one', 'two']);
});

test('Markdown file links follow their own session, leaving web and API links alone', () => {
  const ui = source('ui.html');
  const link = vm.runInNewContext(ui.slice(ui.indexOf('function fileLink('), ui.indexOf('const renderMarkdown =')) + '\nfileLink',
    {URL, location: {origin: 'http://localhost:3001'}});
  assert.equal(link('/blah.png', 'art'), '/api/s/art/paths/blah.png');
  assert.equal(link('blah.png', 'math'), '/api/s/math/files/blah.png');
  assert.equal(link('./a b.md?line=2#L2', 'art'), '/api/s/art/files/a%20b.md?line=2#L2');
  assert.equal(link('/home/me/file.md:3', 'art'), '/api/s/art/paths/home/me/file.md:3');
  for (const href of ['https://example.org', '//example.org/a', 'mailto:x@example.org', '#note', '/api/status', '/#other']) {
    assert.equal(link(href, 'art'), href);
  }
});
