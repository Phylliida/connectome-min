// Run with node --test tests/test_usage.cjs.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');
const preact = require('../app/vendor/preact/preact.min.umd.js');
const html = require('../app/vendor/htm/htm.umd.js').bind(preact.h);
const ui = fs.readFileSync(path.join(__dirname, '../app/src/ui.html'), 'utf8');
new vm.Script(ui.split('<script>')[1].split('</script>')[0]);

function fixture() {
  const calls = [];
  const page = { providers: [{name: 'plan', chatgpt: {}}] };
  const state = {settings: {provider: 'plan'}};
  const code = ui.slice(ui.indexOf('const tokens = (n)'), ui.indexOf("// the session's numbers, and its tools"));
  const app = vm.runInNewContext(code + '\n({planUsage, UsagePanel, loadUsage})', {
    html, page, state, current: () => 'astra', redraw() {}, setInterval() {}, window: { addEventListener() {} }, document: { addEventListener() {} },
    async api(url) { calls.push(url); return app.planUsage.data; },
  });
  const week = {requests: 2, input: 100, cached: 90, output: 40, replies: 5, memories: 1, search: 0, unpriced: 0};
  const row = (name, account, change = {}) => ({name, account, week: {...week, ...change}, all: {...week, replies: 42}});
  app.planUsage.data = {
    accounts: {one: {provider: 'plan'}, two: {provider: 'elsewhere'}},
    sessions: [row('other', 'one', {input: 900, cached: 0, replies: 1}), row('astra', 'one'),
               row('unknown', 'one', {replies: 0, memories: 0, unpriced: 2}), row('different', 'two')],
  };
  return {...app, calls, state, page};
}

function text(node) {
  if (node == null || typeof node === 'boolean') return '';
  if (Array.isArray(node)) return node.map(text).join(' ').replace(/\s+/g, ' ');
  if (typeof node !== 'object') return String(node);
  if (typeof node.type === 'function') return text(node.type(node.props));
  return text(node.props.children);
}

test('shares are scoped to the selected connection, cached tokens are weighted and unpriced rows retain their tokens', () => {
  const {UsagePanel, planUsage, state} = fixture();
  const sidebar = text(UsagePanel({}));
  assert.match(sidebar, /6 estimated credits/);
  assert.match(sidebar, /75.0% of tracked credits/);
  assert.match(sidebar, /90.0% cached/);
  assert.doesNotMatch(sidebar, /different|elsewhere/);
  const report = text(UsagePanel({dashboard: true}));
  assert.match(report, /8 estimated credits/);
  assert.match(report, /16\.4% cached/);
  assert.match(report, /Unpriced requests/);
  assert.ok(report.indexOf('astra') < report.indexOf('other'));
  planUsage.range = 'all';
  assert.match(text(UsagePanel({})), /43 estimated credits/);
  state.settings.provider = 'another';
  assert.equal(UsagePanel({}), null);
});

test('search-only sessions show their spending, even when the chat uses another provider', async () => {
  const {UsagePanel, planUsage, state, calls, loadUsage} = fixture();
  state.settings.provider = 'other';
  state.spent = {search: {input: 1000}};
  planUsage.data.sessions = [{name: 'astra', account: 'two',
    week: {requests: 1, input: 1000, cached: 800, output: 30, replies: 0, memories: 0, search: 2, unpriced: 0}}];
  await loadUsage();
  const sidebar = text(UsagePanel({}));
  assert.match(sidebar, /elsewhere/);
  assert.match(sidebar, /2 estimated credits/);
  assert.match(sidebar, /Search 2/);
  assert.match(sidebar, /100\.0% of tracked credits/);
  assert.match(text(UsagePanel({dashboard: true})), /Memory Search Cached/);
  assert.deepEqual(calls, ['/api/chatgpt/usage']);
});

test('both Search and Usage settings remain accessible', () => {
  const code = ui.slice(ui.indexOf('function Settings()'), ui.indexOf('function ChatGPT('));
  const page = {providers: [], settings: {tab: 'usage'}};
  const Settings = vm.runInNewContext(code + '\nSettings', {html, page, ready: () => true, outside() {},
    UsagePanel: () => 'usage view', Search: () => 'search view'});
  assert.match(text(Settings()), /Search Usage usage view/);
  page.settings.tab = 'search';
  assert.match(text(Settings()), /Search Usage search view/);
});

test("a Claude Code session's panel shows no ChatGPT usage, even after its searches; another session's does", () => {
  const app = fixture();
  app.state.spent = {search: {input: 8800}};
  app.page.providers.push({name: 'claude', command: ['claude']}, {name: 'deepseek', key: 'k'});
  app.state.settings.provider = 'claude';
  assert.equal(app.UsagePanel({}), null);
  app.state.settings.provider = 'deepseek';
  assert.notEqual(app.UsagePanel({}), null);
});

test('Codex checks use just the selected connection, omit expired measurements and discard late replies', async () => {
  const code = ui.slice(ui.indexOf('const windowName = '), ui.indexOf("// the session's main settings"));
  const calls = [], pending = [];
  const CodexLimits = vm.runInNewContext(code + '\nCodexLimits', {
    html, Component: class { setState(patch) { Object.assign(this.state, patch); } },
    document: {visibilityState: 'visible', removeEventListener() {}}, clearInterval() {},
    until: () => 'in 2h', ago: () => 'just now',
    api(path, body) { calls.push([path, body.provider, body.connection]); return new Promise(ok => pending.push(ok)); },
  });
  const view = provider => Object.assign(new CodexLimits(), {props:{provider, connection:`${provider}-id`}, state:{}});
  const a = view('first'), b = view('next');
  const former = a.load(false);
  a.componentWillUnmount();
  const latter = b.load(false);
  assert.deepEqual(calls, [['/api/chatgpt/limits','first','first-id'],['/api/chatgpt/limits','next','next-id']]);
  pending[1]({at: 100, matched: false, windows: [
    {slot:'primary', minutes:300, used:0, reset:4102444800},
    {slot:'secondary', minutes:10080, used:77, reset:100},
  ]});
  pending[0]({at: 100, matched: true, windows: [{slot:'primary', minutes:300, used:91}]});
  await Promise.all([former, latter]);
  assert.equal(a.state.data, undefined);
  const panel = text(b.render(b.props, b.state));
  assert.match(panel, /5-hour 0 *% used Resets in 2h/);
  assert.match(panel, /Weekly Reset time passed/);
  assert.match(panel, /workspace not verified/);
  assert.doesNotMatch(panel, /(91|77) *%/);
});
