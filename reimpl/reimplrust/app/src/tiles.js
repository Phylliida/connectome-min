// Full-screen session layouts. The tree is all that is saved (tiles.rs): each split is rows or
// columns, each leaf a named session or an empty place. The order of sessions in the picker changes
// like Recent; nothing on the desk moves until the user moves it.
const tilePath = d => html`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d=${d} /></svg>`;
const tileIcon = () => tilePath('M2 3h20v8H2z M2 14h7v7H2z M12 14h10v7H12z');
const tileGroup = (axis, items) => items.length === 1 ? items[0] : {axis, items, sizes: items.map(() => 1)};
const tileGrid = (rows, cols, names = []) => tileGroup('y', Array.from({length: rows}, (_, r) =>
  tileGroup('x', Array.from({length: cols}, (_, c) => ({session: names[r * cols + c] ?? null})))));
const tileLeaves = node => node.items ? node.items.flatMap(tileLeaves) : [node];
const copyLayout = layout => JSON.parse(JSON.stringify(layout));

// Choosing a session already on the desk swaps their places: never two editors for the same draft.
function placeSession(root, index, name) {
  const leaves = tileLeaves(root), other = name && leaves.find(n => n.session === name);
  if (other) other.session = leaves[index].session;
  leaves[index].session = name;
}

// A small diagram on each preset tab, including splits that aren't a uniform grid.
function miniature(root) {
  const rects = [];
  function draw(n, x, y, w, h) {
    if (!n.items) {
      rects.push(html`<rect x=${x+0.7} y=${y+0.7} width=${Math.max(0,w-1.4)} height=${Math.max(0,h-1.4)} />`);
      return;
    }
    const total = n.sizes.reduce((a,b) => a+b);
    n.items.forEach((child, i) => {
      const share = n.sizes[i] / total;
      if (n.axis === 'x') { draw(child, x, y, w*share, h); x += w*share; }
      else { draw(child, x, y, w, h*share); y += h*share; }
    });
  }
  draw(root, 0, 0, 24, 20);
  return html`<svg viewBox="0 0 24 20" fill="none" stroke="currentColor" stroke-width="1.2" aria-hidden="true">${rects}</svg>`;
}

function tileManager({page, redraw, ago, status, titles, listSessions, Timer, JobCount}) {
  let saved, index, edit, before, saving, error, picker, focus, active, connection, connecting, refresh, alerts = 0;
  const layout = () => edit || saved?.layouts[index];
  const back = () => decodeURIComponent(location.hash.slice(1)).slice('tiles:'.length);
  const close = () => { location.hash = back(); };
  const mounted = new Map();
  const focused = () => focus || document.activeElement?.dataset.session;
  function expand(name) {
    const left = focused();
    focus = name && focus !== name ? name : null;
    document.activeElement?.blur();
    redraw();
    status(left);
  }
  function select(i) {
    index = i;
    before = index;
    focus = edit = error = picker = null;
    alerts = 0;
    try { localStorage.setItem('tiles', layout().name); } catch { /* keep it for this page */ }
    redraw();
  }
  async function load() {
    const opened = active;
    try {
      const data = await api('/api/tiles');
      if (!page.sessions.length) await listSessions();
      if (active !== opened) return;
      saved = data;
      if (!saved.layouts.length) {
        const names = new Set([back(), ...recentSessions(page.sessions).map(s => s.name)]);
        const latest = [...names].filter(name => page.sessions.some(s => s.name === name));
        saved.layouts.push({name: 'Overview', root: tileGrid(2, 2, latest)});
      }
      let last;
      try { last = localStorage.getItem('tiles'); } catch { /* first layout */ }
      select(Math.max(0, saved.layouts.findIndex(l => l.name === last)));
    } catch (e) { if (active === opened) { error = e.message; redraw(); } }
  }
  async function save(remove = false) {
    if (saving) return;
    const opened = active, layouts = [...saved.layouts];
    if (remove) {
      if (!confirm(`Delete the layout “${edit.name}”? Its sessions will stay.`)) return;
      layouts.splice(index, 1);
    } else {
      edit.name = edit.name.trim();
      layouts[index] = edit;
    }
    saving = true;
    redraw();
    try {
      const got = await api('/api/tiles', {revision: saved.revision, layouts});
      if (active !== opened) return;
      saved = got;
      select(Math.min(index, layouts.length - 1));
    } catch (e) { if (active === opened) error = e.message; }
    finally { if (active === opened) { saving = false; redraw(); } }
  }
  function choose(leaf, session) {
    if (saving) return;
    if (session === leaf.session) { picker = null; redraw(); return; }
    const immediate = !edit;
    const at = tileLeaves(layout().root).indexOf(leaf);
    if (at < 0) return;
    if (immediate) edit = copyLayout(layout());
    placeSession(edit.root, at, session);
    picker = null;
    if (immediate) save();
    redraw();
  }
  function fresh(root) {
    let n = saved.layouts.length + 1;
    while (saved.layouts.some(l => l.name === `Layout ${n}`)) n++;
    edit = {name: `Layout ${n}`, root};
    index = saved.layouts.length;
    picker = null;
    redraw();
  }
  function cancel() {
    edit = error = picker = null;
    index = before;
    redraw();
  }
  function open(leaf = null) {
    picker = {leaf, query: '', sessions: recentSessions(page.sessions)};
    redraw();
  }

  // Keep Recent up to date when chats finish together without reordering an open picker.
  function finished() {
    if (!refresh) refresh = setTimeout(() => { refresh = null; listSessions().catch(() => {}); }, 300);
  }

  // A single request for the mounted chats. Fold a whole redraw's mounts/unmounts into one change.
  function changed() {
    if (connecting) return;
    connecting = true;
    queueMicrotask(() => { connecting = false; subscribe(); });
  }
  async function subscribe() {
    connection?.abort();
    if (!active || !mounted.size || document.hidden) return;
    const takes = new Map([...mounted].map(([name, view]) => [name, view.receiver()]));
    const {signal} = connection = new AbortController();
    try {
      await readEvents('/api/tiles/stream', post({sessions: [...takes.keys()]}, signal), ([name, event]) => takes.get(name)?.(event));
    } catch (e) { if (!signal.aborted) console.warn('Tiles:', e); }
    if (signal.aborted) return;
    mounted.forEach(view => view.reconnecting());
    setTimeout(() => { if (!signal.aborted) subscribe(); }, 2000);
  }

  // A shadow root scopes IDs (the editor, log, tool cards, file input...) and CSS without loading a
  // separate page in every tile. A stream update redraws only the chat to which the event belongs.
  class Chat extends preact.Component {
    componentDidMount() {
      const name = this.props.name, root = this.base.attachShadow({mode:'open'});
      root.append(document.querySelector('style').cloneNode(true), document.querySelector('link[rel=stylesheet]').cloneNode(true), document.createElement('main'));
      this.view = createView({name, root, parent: page, finished});
      const log = root.getElementById('log');
      let following = true;
      log.addEventListener('scroll', () => {
        if (log.clientHeight) following = log.scrollHeight - log.scrollTop - log.clientHeight < 48;
      });
      this.resize = new ResizeObserver(() => { if (following) log.scrollTop = log.scrollHeight; });
      this.resize.observe(log);
      mounted.set(name, this.view);
      changed();
    }
    componentWillUnmount() {
      if (mounted.get(this.props.name) === this.view) mounted.delete(this.props.name);
      this.resize.disconnect();
      this.view.dispose();
      changed();
    }
    render({name}) { return html`<div class="tile-chat" data-session=${name} onFocusIn=${() => status()} />`; }
  }

  function split(n, parent, i, axis) {
    if (parent?.axis === axis) {
      parent.items.splice(i + 1, 0, {session:null});
      parent.sizes.splice(i + 1, 0, parent.sizes[i]);
    } else {
      const group = tileGroup(axis, [n, {session:null}]);
      if (parent) parent.items[i] = group;
      else edit.root = group;
    }
    redraw();
  }
  function remove(parent, i) {
    parent.items.splice(i, 1);
    parent.sizes.splice(i, 1);
    if (parent.items.length === 1) {
      const [only] = parent.items;
      delete parent.items;
      delete parent.sizes;
      delete parent.axis;
      Object.assign(parent, only);
    }
    redraw();
  }
  function tracks(n) {
    const axis = n.axis === 'x' ? 'gridTemplateColumns' : 'gridTemplateRows';
    const total = n.sizes.reduce((a,b) => a+b);
    return {[axis]: n.sizes.map(w => `minmax(0, ${n.items.length*w/total}fr)`).join(edit ? ' 9px ' : ' 5px ')};
  }
  function resize(e, n, i) {
    if (saving || e.button !== 0) return;
    e.preventDefault();
    const bar = e.currentTarget, box = bar.parentElement, x = n.axis === 'x';
    const pos = ev => x ? ev.clientX : ev.clientY, start = pos(e);
    const scale = n.sizes.reduce((a,b) => a+b) / ((x ? box.clientWidth : box.clientHeight) - (n.sizes.length-1)*9);
    const a = n.sizes[i-1], sum = a + n.sizes[i];
    const low = Math.min(a, minimum(n.items[i-1], n.axis)*scale);
    const high = Math.max(a, sum - minimum(n.items[i], n.axis)*scale);
    bar.setPointerCapture(e.pointerId);
    bar.onpointermove = ev => {
      const size = Math.min(high, Math.max(low, a + (pos(ev)-start)*scale));
      n.sizes.splice(i-1, 2, size, sum-size);
      Object.assign(box.style, tracks(n));
    };
    bar.onlostpointercapture = () => { bar.onpointermove = null; };
  }
  function tree(n, parent, i, room) {
    if (n.items) return html`<div class="tile-split" style=${tracks(n)}>${n.items.map((child, j) => [
      j > 0 && html`<div class=${edit ? 'tile-grab '+n.axis : ''} onPointerDown=${edit ? e => resize(e,n,j) : null}></div>`,
      tree(child, n, j, room),
    ])}</div>`;
    const name = n.session, phase = page.status[name], exists = name && page.sessions.some(s => s.name === name);
    return html`<article class=${'tile'+(name && name === focus ? ' expanded' : '')}>
      ${name && html`<header data-session=${name}>
        <button class=${'tile-title '+(phase || '')} title=${name} onClick=${() => edit ? open(n) : expand(name)}>${name}</button>
        ${!focus && html`<button class="icon" title="Choose session" aria-label="Choose session" onClick=${() => open(n)}>${tilePath('M6 9l6 6 6-6')}</button>`}
        <${JobCount} name=${name} />
        <small title=${titles[phase]}>${({working:'Working',asking:'Waiting',unseen:'Done',failed:'Failed'})[phase]}</small>
        ${!edit && html`<button class="icon" title=${focus ? 'Back to tiles' : 'Expand'} onClick=${() => expand(name)}>${tilePath(focus ? 'M20 12H4l7-7M4 12l7 7' : 'M9 4H4v5m11-5h5v5M4 15v5h5m6 0h5v-5')}</button>`}
      </header>`}
      ${exists ? html`<${Chat} key=${name} name=${name} />` : html`<button class="tile-pick" onClick=${() => open(n)}>${name ? 'Session missing · Replace' : '+ Choose session'}</button>`}
      ${edit && !saving && html`<footer>
        ${room && html`<button title="Split into columns" onClick=${() => split(n,parent,i,'x')}>${tilePath('M2 4h20v16H2z M12 4v16')} Columns</button>
          <button title="Split into rows" onClick=${() => split(n,parent,i,'y')}>${tilePath('M2 4h20v16H2z M2 12h20')} Rows</button>`}
        ${parent && html`<button title="Remove tile" aria-label="Remove tile" onClick=${() => remove(parent,i)}>×</button>`}
      </footer>`}
    </article>`;
  }
  const minimum = (n, axis) => {
    if (!n.items) return axis === 'x' ? 215 : (edit ? 185 : 134);
    const sizes = n.items.map(item => minimum(item, axis));
    return n.axis === axis ? sizes.reduce((a,b) => a+b) + (edit ? 9 : 5)*(sizes.length-1) : Math.max(...sizes);
  };
  function Picker() {
    const {leaf, query, sessions} = picker;
    const list = sessions.filter(s => s.name.toLowerCase().includes(query.toLowerCase()));
    const taken = tileLeaves(layout().root).map(n => n.session);
    const action = name => name === leaf.session ? 'Here' : taken.includes(name) ? (leaf.session ? 'Swap' : 'Move here') : '';
    return html`<dialog id="tile-picker" ref=${d => d && !d.open && d.showModal()} onClose=${() => { picker = null; redraw(); }} onClick=${e => {
      if (e.target !== e.currentTarget) return;
      const r = e.target.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) e.target.close();
    }}>
      <header><b>${leaf ? 'Choose session' : 'New layout'}</b><button aria-label="Close" onClick=${() => { picker = null; redraw(); }}>×</button></header>
      ${leaf ? html`<input placeholder="Search sessions · recent first" autofocus onInput=${e => { picker.query = e.target.value; redraw(); }}
        onKeyDown=${e => { if (e.key === 'Enter' && list.length) choose(leaf, list[0].name); }} />
        <div class="tile-options">${list.map(s => html`<button key=${s.name} onClick=${() => choose(leaf, s.name)} title=${s.workspace}>
          <span class=${page.status[s.name]}>${s.name}</span><small>${action(s.name) || ago(s.modified)}</small></button>`)}
          ${!list.length && 'No matches'}</div>
        ${leaf.session && html`<button onClick=${() => choose(leaf,null)}>Clear tile</button>`}` : html`
        <small>Rows × columns</small>
        <div class="tile-choices">${Array.from({length:25},(_,k) => {
          const rows = 1+Math.floor(k/5), cols = 1+k%5;
          return html`<button onClick=${() => fresh(tileGrid(rows,cols))}>${rows} × ${cols}</button>`;
        })}</div>
        <button onClick=${() => fresh(tileGroup('y',[{session:null},tileGrid(1,3)]))}>${tileIcon()} Main + three</button>
        <button onClick=${() => fresh(copyLayout(layout().root))}>Duplicate current</button>`}
    </dialog>`;
  }
  function toolbar(names) {
    const waiting = names.filter(n => page.status[n] === 'asking'), failed = names.filter(n => page.status[n] === 'failed');
    const needs = [...waiting,...failed];
    return html`<nav aria-label="Tile layouts">
      <button class="icon" title="Leave tiles" aria-label="Leave tiles" onClick=${close}>${tileIcon()}</button>
      <${Timer} />
      <${JobCount} />
      ${edit ? html`<input aria-label="Layout name" maxlength="40" value=${edit.name} onInput=${e => edit.name=e.target.value} disabled=${saving} />
        <span class="tile-tip">Split a tile, drag a divider or choose sessions.</span>
        ${index < saved.layouts.length && saved.layouts.length > 1 && html`<button disabled=${saving} onClick=${() => save(true)}>Delete layout</button>`}
        <button disabled=${saving} onClick=${cancel}>Cancel</button><button class="tile-save" disabled=${saving} onClick=${() => save()}>${saving?'Saving…':'Save'}</button>` : html`
        ${focus ? html`<button onClick=${() => expand(null)}>← ${layout().name}</button>` : html`
          <div class="tile-tabs">${saved.layouts.map((l,j) => html`<button aria-pressed=${index===j} onClick=${() => select(j)}>${miniature(l.root)}${l.name}</button>`)}</div>
          <button class="icon" title="New layout" aria-label="New layout" onClick=${() => open()}>${tilePath('M12 5v14M5 12h14')}</button>`}
        <span class="tile-space"></span>
        ${needs.length > 0 && html`<button title="Next session needing attention" onClick=${() => expand(needs[alerts++ % needs.length])}>
          ${waiting.length > 0 && html`<span class="asking">${waiting.length} waiting</span>`}
          ${failed.length > 0 && html`<span class="failed">${failed.length} failed</span>`}</button>`}
        ${focus ? html`<button onClick=${() => location.hash=focus}>Open session</button>` : html`<button onClick=${() => { edit = copyLayout(layout()); redraw(); }}>Edit layout</button>`}
        <button class="icon" aria-label="Close tiles" title="Close tiles" onClick=${close}>${tilePath('M5 5l14 14M5 19L19 5')}</button>`}
    </nav>`;
  }
  function keys(e) {
    if (e.key !== 'Escape' || page.calendar || page.jobsOpen || picker || saving || e.defaultPrevented || (!focus && e.target.closest('.tile-chat'))) return;
    if (focus) expand(null); else if (edit) cancel(); else close();
  }
  class View extends preact.Component {
    componentDidMount() {
      active = this;
      saving = false;
      window.addEventListener('keydown', keys);
      load();
    }
    componentWillUnmount() {
      active = saved = edit = error = picker = focus = null;
      clearTimeout(refresh);
      refresh = null;
      window.removeEventListener('keydown', keys);
      connection?.abort();
    }
    render() {
      if (!saved) return html`<nav><button onClick=${close}>← Back</button>${error || 'Loading layouts…'}</nav>`;
      const root = layout().root, leaves = tileLeaves(root);
      return html`${toolbar(leaves.map(l => l.session).filter(Boolean))}
        ${error && html`<div role="alert" class="warn">${error}</div>`}
        <div class=${'tile-desk'+(focus?' solo':'')}><div style=${{minWidth:minimum(root,'x'), minHeight:minimum(root,'y')}}>${tree(root,null,0,leaves.length < 25)}</div></div>
        ${picker && html`<${Picker} />`}`;
    }
  }
  return {View, focused, subscribe};
}
