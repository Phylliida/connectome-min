// The timer's days (ui.html, activity.rs): stretches split at local midnights, in a zone with daylight
// saving. Run with node --test tests/test_activity.cjs.
process.env.TZ = 'America/New_York';   // before any Date: its clocks change on 2026-03-08 and 2026-11-01
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const ui = fs.readFileSync(path.join(__dirname, '../app/src/ui.html'), 'utf8');
const code = ui.slice(ui.indexOf('// the timer (activity.rs)'), ui.indexOf("// the timer's end"));
const timer = vm.runInNewContext(code + '\n({byDay, worked, weekStart, dayKey, dayStart, nextDay, calendarWeeks, hours, runs, shading})', {
  window: { addEventListener() {} }, document: {}, setInterval() {}, fetch() {}, api() {}, html() {}, redraw() {}, draw() {}, page: {},
});
const local = (text) => new Date(text).getTime();   // a local time, as 2026-03-08T01:30
const H = 36e5, M = 6e4;
const plain = (v) => JSON.parse(JSON.stringify(v));   // a value made in the page's context, as this one's, to compare deeply

test('a stretch is split at each local midnight it crosses, and the days add up to it', () => {
  const days = timer.byDay([[local('2026-12-12T23:58'), local('2026-12-13T00:03')]]);
  assert.deepEqual([...days.keys()], ['2026-12-12', '2026-12-13']);
  assert.equal(timer.worked(days.get('2026-12-12')), 2 * M);
  assert.equal(timer.worked(days.get('2026-12-13')), 3 * M);
  const long = [[local('2026-12-10T22:00'), local('2026-12-13T01:00')]];   // over two midnights and more
  const split = timer.byDay(long);
  assert.deepEqual([...split.keys()], ['2026-12-10', '2026-12-11', '2026-12-12', '2026-12-13']);
  assert.equal([...split.values()].reduce((sum, p) => sum + timer.worked(p), 0), long[0][1] - long[0][0]);
  assert.equal(timer.worked(split.get('2026-12-11')), 24 * H);
});

test('days are as long as the clocks make them: 23 hours in spring, 25 in autumn', () => {
  const spring = timer.byDay([[local('2026-03-07T23:00'), local('2026-03-09T00:30')]]);
  assert.equal(timer.worked(spring.get('2026-03-07')), 1 * H);
  assert.equal(timer.worked(spring.get('2026-03-08')), 23 * H);
  assert.equal(timer.worked(spring.get('2026-03-09')), 30 * M);
  const autumn = timer.byDay([[local('2026-11-01T00:00'), local('2026-11-02T00:00')]]);
  assert.deepEqual([...autumn.keys()], ['2026-11-01']);
  assert.equal(timer.worked(autumn.get('2026-11-01')), 25 * H);
  assert.equal(timer.nextDay(local('2026-03-08T12:00')) - timer.dayStart(local('2026-03-08T12:00')), 23 * H);
  // the hour 1:00-2:00 that comes twice in autumn is one day's, both times
  const twice = local('2026-11-01T01:30');
  assert.deepEqual([...timer.byDay([[twice, twice + H]]).keys()], ['2026-11-01']);
});

test('a work week starts on Saturday, and the calendar shows whole weeks', () => {
  for (const [day, saturday] of [['2026-12-10T15:00', '2026-12-05'], ['2026-12-11T23:59', '2026-12-05'], ['2026-12-12T00:00', '2026-12-12'], ['2026-12-13T09:00', '2026-12-12'], ['2026-03-10T12:00', '2026-03-07']]) {
    assert.equal(timer.dayKey(timer.weekStart(local(day))), saturday, day);
    assert.equal(timer.weekStart(local(day)), local(saturday + 'T00:00'));
  }
  for (const month of ['2026-03-01', '2026-11-01', '2026-12-01', '2027-02-01']) {
    const weeks = timer.calendarWeeks(local(month + 'T00:00'));
    assert.ok(weeks.every((w) => w.length === 7 && new Date(w[0]).getDay() === 6 && w.every((d) => d === timer.dayStart(d))), month);
    const keys = weeks.flat().map(timer.dayKey);
    assert.equal(new Set(keys).size, keys.length, month);   // no day twice, even where the clocks change
    assert.ok(keys.includes(month) && keys.every((k, i) => i === 0 || timer.nextDay(weeks.flat()[i - 1]) === weeks.flat()[i]), month);
  }
});

test('time reads in hours and minutes, and a little under a minute shows', () => {
  assert.deepEqual([0, 20e3, 30e3, 60e3, 59 * M, 60 * M, 61 * M, 25 * H].map(timer.hours), ['0m', '<1m', '1m', '1m', '59m', '1h 00m', '1h 01m', '25h 00m']);
});

test('linked harnesses: each piece keeps whose it is, a day reads as runs, and each harness has its share', () => {
  const [a, b] = [local('2026-12-13T09:00'), local('2026-12-13T09:20')];
  const day = timer.byDay([[a, b, 0], [b, b + 15e3, 1], [b + 15e3, b + 30e3, 0], [b + 30e3, b + 10 * M, 1], [b + 20 * M, b + 22 * M, 1]]).get('2026-12-13');
  assert.equal(timer.worked(day), 20 * M + 10 * M + 2 * M);
  assert.equal(timer.worked(day, 0) + timer.worked(day, 1), timer.worked(day));
  assert.equal(timer.worked(day, 0), 20 * M + 15e3);
  assert.deepEqual(plain(timer.runs(day)), [[a, b + 10 * M, [0, 1]], [b + 20 * M, b + 22 * M, [1]]]);
  // a stretch from before linking (no harness) is this harness's
  assert.deepEqual(plain(timer.byDay([[a, b]]).get('2026-12-13')), [[a, b, 0]]);
});

test('a day is shaded by its share of the busiest day shown, never past 50%', () => {
  const days = timer.byDay([[local('2026-12-01T09:00'), local('2026-12-01T10:00')], [local('2026-12-02T08:00'), local('2026-12-02T17:00')], [local('2026-12-03T09:00'), local('2026-12-03T12:00')]]);
  const shade = timer.shading(days);
  assert.deepEqual([1, 9, 3].map((h) => shade(h * H)), [13, 50, 22]);   // the 9-hour day, the busiest, is the darkest
  assert.equal(timer.shading(timer.byDay([[0, H]]))(H), 19);           // under 4 h, scaled to 4 h
});

test('real movement counts in a visible tile; all tiles share one throttle and send no input data', () => {
  const listeners = {}, sent = [], document = {visibilityState: 'visible'};
  let now = 15000;
  const input = ui.slice(ui.indexOf("// not 'scroll':"), ui.indexOf('try { page.folded ='));
  vm.runInNewContext('let pinged = 0; const PING = 15000;\n' + input, {
    window: {addEventListener(kind, handler) { listeners[kind] = handler; }}, document,
    Date: {now: () => now}, current: () => 'main', post: v => v, loadTimer() {},
    async fetch(path, body) { sent.push([path, plain(body)]); },
  });
  const event = (kind, session, movementX) => listeners[kind]({
    target: {closest: () => session && {dataset: {session}}}, movementX, movementY: 0, clientX: 13, key: 'A',
  });
  event('pointermove', 'left', 0);
  event('pointermove', 'right', 3);
  event('keydown', 'left');
  now += 15000;
  document.visibilityState = 'hidden';
  event('pointermove', 'left', 4);
  document.visibilityState = 'visible';
  event('pointermove', null, 1);
  assert.deepEqual(sent, [['/api/activity', {session: 'right'}], ['/api/activity', {session: 'main'}]]);
  assert.equal(listeners.scroll, undefined);
});
