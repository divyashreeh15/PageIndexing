/* PageIndexing — Client v7  ·  Dark Editorial + Multi-Document + Visual Tree */

const App = {
  res: null, doc: '', pg: 1, pages: 1, hl: [], _nodeIdx: 0,
  mode: 'single', // 'single' or 'multi'

  // ── Mode toggle ────────────────────────────────────────────────────
  setMode(m) {
    this.mode = m;
    $('modeSingle').classList.toggle('active', m === 'single');
    $('modeMulti').classList.toggle('active', m === 'multi');
    $('singleDocSelect').style.display = m === 'single' ? '' : 'none';
    $('multiDocSelect').style.display = m === 'multi' ? '' : 'none';
    $('singlePills').style.display = m === 'single' ? '' : 'none';
    $('multiPills').style.display = m === 'multi' ? '' : 'none';
  },

  // ── Query ──────────────────────────────────────────────────────────
  async query() {
    const q = $('q').value.trim();
    if (!q) return;

    if (this.mode === 'multi') {
      return this.queryMulti(q);
    }

    const d = $('doc').value;
    if (!d) return;
    $('btn').disabled = true;
    $('load').classList.add('on');
    hide('result'); hide('empty');
    try {
      const r = await post('/api/query', { question: q, document: d });
      this.res = r; this.doc = d;
      this.hl = r.highlight_terms || [];
      this.show(r);
      sessionStorage.setItem('r', JSON.stringify(r));
      sessionStorage.setItem('d', d);
    } catch (e) { this.err(e.message); }
    finally { $('btn').disabled = false; $('load').classList.remove('on'); }
  },

  // ── Multi-document query ───────────────────────────────────────────
  async queryMulti(q) {
    const checks = document.querySelectorAll('#docChecks input[type=checkbox]:checked');
    const docs = Array.from(checks).map(c => c.value);

    $('btn').disabled = true;
    $('load').classList.add('on');
    const loadTxt = $('load').querySelector('.loading-text');
    if (loadTxt) loadTxt.textContent = `Searching across ${docs.length || 'all'} document(s)…`;
    hide('result'); hide('empty');

    try {
      const r = await post('/api/query-multi', {
        question: q,
        documents: docs,
        top_k_docs: 2,
      });
      this.res = r;
      this.hl = r.highlight_terms || [];
      this.showMulti(r);
    } catch (e) { this.err(e.message); }
    finally {
      $('btn').disabled = false;
      $('load').classList.remove('on');
      const loadTxt2 = $('load').querySelector('.loading-text');
      if (loadTxt2) loadTxt2.textContent = 'Searching document…';
    }
  },

  showMulti(r) {
    const el = $('result'); if (!el) return;
    el.style.display = '';

    const cl = { high: 'conf-high', medium: 'conf-medium', low: 'conf-low' }[(r.confidence||'').toLowerCase()] || 'conf-low';
    const figs = (r.key_figures||[]).map((f,i) => `<span class="fig" style="animation-delay:${i*.08}s">${h(f)}</span>`).join('');
    const docsUsed = (r.documents_used||[]).map(d => `<span class="doc-tag">${h(d.replace(/_/g, ' '))}</span>`).join('');

    // Per-document breakdown
    let perDocHtml = '';
    if (r.per_document_results && r.per_document_results.length > 1) {
      perDocHtml = '<div class="per-doc-section"><div class="per-doc-title">Per-Document Results</div>';
      for (const pr of r.per_document_results) {
        const pcl = { high: 'conf-high', medium: 'conf-medium', low: 'conf-low' }[(pr.confidence||'').toLowerCase()] || 'conf-low';
        const pFigs = (pr.key_figures||[]).map(f => `<span class="fig-sm">${h(f)}</span>`).join('');
        const prHl = (pr.highlight_terms||[]).length ? encodeURIComponent(pr.highlight_terms.join('||')) : '';
        const prPages = (pr.source_pages || []).slice(0, 2);
        const prProof = prPages.map(p => `
          <div class="proof-card-sm" onclick="this.classList.toggle('zoomed')">
            <div class="proof-label">Page ${p}</div>
            <img class="proof-img" src="/api/page/${encodeURIComponent(pr.doc_name)}/${p}${prHl ? '?highlight='+prHl : ''}" loading="lazy">
          </div>
        `).join('');

        perDocHtml += `
          <div class="per-doc-card">
            <div class="per-doc-head">
              <span class="doc-tag">${h((pr.doc_name||'').replace(/_/g, ' '))}</span>
              <span class="conf ${pcl}" style="font-size:.7rem;">${h((pr.confidence||'?').toUpperCase())}</span>
            </div>
            <p class="per-doc-answer">${h(pr.answer||'')}</p>
            ${pFigs ? `<div class="figures" style="margin:.4rem 0;">${pFigs}</div>` : ''}
            ${prProof ? `<div class="proof-grid-sm">${prProof}</div>` : ''}
          </div>
        `;
      }
      perDocHtml += '</div>';
    }

    el.innerHTML = `
      <div class="answer multi-answer">
        <div class="answer-head">
          <span class="conf ${cl}">${h((r.confidence||'?').toUpperCase())}</span>
          <span class="label">cross-document</span>
        </div>
        ${docsUsed ? `<div class="docs-used">${docsUsed}</div>` : ''}
        <p>${h(r.answer || 'No answer generated.')}</p>
        ${figs ? `<div class="figures">${figs}</div>` : ''}
      </div>
      ${perDocHtml}
    `;
  },

  show(r) {
    const el = $('result'); if (!el) return;
    el.style.display = '';

    const cl = { high: 'conf-high', medium: 'conf-medium', low: 'conf-low' }[(r.confidence||'').toLowerCase()] || 'conf-low';
    const figs = (r.key_figures||[]).map((f,i) => `<span class="fig" style="animation-delay:${i*.08}s">${h(f)}</span>`).join('');

    const hlP = this.hl.length ? encodeURIComponent(this.hl.join('||')) : '';
    const srcPages = (r.source_pages || []).slice(0, 4);
    const proofCards = srcPages.map(p => `
      <div class="proof-card" onclick="this.classList.toggle('zoomed')">
        <div class="proof-label">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
          Page ${p}
          ${hlP ? `<span class="hl-dot"></span><span class="hl-txt">highlighted</span>` : ''}
        </div>
        <img class="proof-img" src="/api/page/${encodeURIComponent(this.doc)}/${p}${hlP ? '?highlight='+hlP : ''}" alt="Page ${p}" loading="lazy">
      </div>
    `).join('');

    el.innerHTML = `
      <div class="answer">
        <div class="answer-head">
          <span class="conf ${cl}">${h((r.confidence||'?').toUpperCase())}</span>
          <span class="label">confidence</span>
        </div>
        <p>${h(r.answer || 'No answer generated.')}</p>
        ${figs ? `<div class="figures">${figs}</div>` : ''}
      </div>

      ${srcPages.length ? `
      <div class="proof-section">
        <div class="proof-title">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>
          Source proof — numbers highlighted on the original PDF
        </div>
        <div class="proof-grid">${proofCards}</div>
      </div>` : ''}

      <a href="/trace" class="more-link" onclick="sessionStorage.setItem('r',JSON.stringify(App.res));sessionStorage.setItem('d','${h(this.doc)}');">
        View full trace &amp; document tree &rarr;
      </a>
    `;
  },

  err(msg) {
    const el = $('result'); if (!el) return;
    el.style.display = '';
    el.innerHTML = `<div class="err"><strong>Error</strong><p>${h(msg)}</p></div>`;
  },

  setQ(t) { const i = $('q'); if (i) { i.value = t; i.focus(); } },

  // ── Trace Page ─────────────────────────────────────────────────────
  async initTrace() {
    const sel = $('tDoc'); if (!sel) return;
    const sd = sessionStorage.getItem('d');
    if (sd) sel.value = sd;
    await this.loadTree(sel.value);
    const sr = sessionStorage.getItem('r');
    if (sr) { const r = JSON.parse(sr); this.res = r; this.hl = r.highlight_terms || []; this.traceResult(r); }
    sel.addEventListener('change', () => this.loadTree(sel.value));
  },

  async loadTree(doc) {
    if (!doc) return;
    try {
      const d = await get(`/api/tree/${encodeURIComponent(doc)}`);
      this.doc = doc; this.pages = d.stats.pages;
      this.renderStats(d.stats);
      const c = $('tree');
      if (c) {
        c.innerHTML = '';
        this._nodeIdx = 0;
        this.mkVisualTree(d.structure, c, 0);
      }
    } catch (e) { console.error(e); }
  },

  renderStats(s) {
    const el = $('stats'); if (!el) return;
    el.innerHTML = [
      ['Pages', s.pages, '\u{1F4C4}'],
      ['Tables', s.tables, '\u{1F4CA}'],
      ['Terms', (s.terms||0).toLocaleString(), '\u{1F50D}'],
      ['Nodes', s.tree_nodes, '\u{1F333}']
    ].map(([l,v,icon])=>`<div class="stat"><b>${v}</b><small>${icon} ${l}</small></div>`).join('');
  },

  // ── Visual Tree Renderer ───────────────────────────────────────────
  mkVisualTree(nodes, container, depth) {
    const list = Array.isArray(nodes) ? nodes : [nodes];
    for (const n of list) {
      const has = n.nodes && n.nodes.length > 0;
      const idx = this._nodeIdx++;
      const delay = Math.min(idx * 0.04, 1.2);
      const pageSpan = (n.end_index || 0) - (n.start_index || 0) + 1;

      // Node card
      const card = document.createElement('div');
      card.className = 'vnode';
      card.dataset.depth = depth;
      card.style.animationDelay = `${delay}s`;

      // Accent bar
      const accent = document.createElement('div');
      accent.className = 'vnode-accent';
      card.appendChild(accent);

      // Body
      const body = document.createElement('div');
      body.className = 'vnode-body';

      const title = document.createElement('div');
      title.className = 'vnode-title';
      title.textContent = n.title || 'Untitled';
      title.title = n.title || '';
      body.appendChild(title);

      const meta = document.createElement('div');
      meta.className = 'vnode-meta';

      // Page range tag
      const pTag = document.createElement('span');
      pTag.className = 'vnode-tag pages';
      pTag.textContent = `p.${n.start_index||'?'}\u2013${n.end_index||'?'} (${pageSpan}pg)`;
      meta.appendChild(pTag);

      // Node ID tag
      if (n.node_id) {
        const idTag = document.createElement('span');
        idTag.className = 'vnode-tag id';
        idTag.textContent = `#${n.node_id}`;
        meta.appendChild(idTag);
      }

      // Children count tag
      if (has) {
        const cTag = document.createElement('span');
        cTag.className = 'vnode-tag children';
        cTag.textContent = `${n.nodes.length} sub`;
        meta.appendChild(cTag);
      }

      body.appendChild(meta);
      card.appendChild(body);

      // Toggle button
      const toggle = document.createElement('div');
      toggle.className = has ? 'vnode-toggle open' : 'vnode-toggle leaf';
      toggle.innerHTML = '<span class="vnode-arrow">\u25B6</span>';
      card.appendChild(toggle);

      container.appendChild(card);

      // Click to navigate
      card.addEventListener('click', e => {
        if (e.target.closest('.vnode-toggle')) return;
        document.querySelectorAll('.vnode.active').forEach(x => x.classList.remove('active'));
        card.classList.add('active');
        this.viewPg(n.start_index || 1);
      });

      // Children
      if (has) {
        const kids = document.createElement('div');
        kids.className = 'vnode-children expanded';
        container.appendChild(kids);

        toggle.addEventListener('click', e => {
          e.stopPropagation();
          toggle.classList.toggle('open');
          if (kids.classList.contains('collapsed')) {
            kids.classList.remove('collapsed');
            kids.classList.add('expanded');
            kids.style.maxHeight = kids.scrollHeight + 'px';
          } else {
            kids.style.maxHeight = kids.scrollHeight + 'px';
            requestAnimationFrame(() => {
              kids.classList.add('collapsed');
              kids.classList.remove('expanded');
            });
          }
        });

        this.mkVisualTree(n.nodes, kids, depth + 1);
        // Set initial max-height after rendering children
        requestAnimationFrame(() => { kids.style.maxHeight = kids.scrollHeight + 'px'; });
      }
    }
  },

  traceResult(r) {
    const el = $('traceRes'); if (!el) return;
    const cl = { high: 'conf-high', medium: 'conf-medium', low: 'conf-low' }[(r.confidence||'').toLowerCase()] || 'conf-low';
    const hlP = this.hl.length ? encodeURIComponent(this.hl.join('||')) : '';
    const evPgs = (r.source_pages||[]).slice(0, 3);
    const evHtml = evPgs.map(p => `
      <div class="proof-card" onclick="this.classList.toggle('zoomed')">
        <div class="proof-label">Page ${p} ${hlP?`<span class="hl-dot"></span><span class="hl-txt">highlighted</span>`:''}</div>
        <img class="proof-img" src="/api/page/${encodeURIComponent(this.doc)}/${p}${hlP?'?highlight='+hlP:''}" loading="lazy">
      </div>
    `).join('');

    el.innerHTML = `
      <div class="answer">
        <div class="answer-head"><span class="conf ${cl}">${h((r.confidence||'?').toUpperCase())}</span>
        <span class="label">${h(r.question||'')}</span></div>
        <p>${h(r.answer||'')}</p>
        ${(r.key_figures||[]).length?`<div class="figures">${r.key_figures.map(f=>`<span class="fig">${h(f)}</span>`).join('')}</div>`:''}
      </div>
      ${evPgs.length?`<div class="proof-section"><div class="proof-title"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>Source proof</div><div class="proof-grid">${evHtml}</div></div>`:''}
    `;
  },

  // ── Page Viewer ────────────────────────────────────────────────────
  async viewPg(p) {
    if (!this.doc) return;
    this.pg = p;
    const img = $('pvImg'), lbl = $('pvLbl'), em = $('pvEmpty');
    const hlP = this.hl.length ? '?highlight=' + encodeURIComponent(this.hl.join('||')) : '';
    if (img) { img.src = `/api/page/${encodeURIComponent(this.doc)}/${p}${hlP}`; img.style.display = 'block'; }
    if (lbl) lbl.textContent = `Page ${p} / ${this.pages}`;
    if (em) em.style.display = 'none';
    try { const d = await get(`/api/page-text/${encodeURIComponent(this.doc)}/${p}`); this.pgTables(d); } catch(e) {}
  },

  pgTables(d) {
    const el = $('pgTbl'); if (!el) return;
    if (!d.tables || !d.tables.length) { el.innerHTML = '<div style="color:var(--dim);font-size:.76rem;">No tables on this page.</div>'; return; }
    el.innerHTML = d.tables.map(t => `
      <div class="acc-h" onclick="this.classList.toggle('open');this.nextElementSibling.classList.toggle('open');">
        ${h(t.table_id||'Table')} \u2014 ${h((t.headers||[]).slice(0,3).join(', '))}
        <span class="ch">\u25B6</span>
      </div>
      <div class="acc-b"><div class="md-t">${mdTbl(t.markdown||'')}</div></div>
    `).join('');
  },

  prev() { if (this.pg > 1) this.viewPg(this.pg - 1); },
  next() { if (this.pg < this.pages) this.viewPg(this.pg + 1); },

  // ── Upload ─────────────────────────────────────────────────────────
  handleDrop(e) {
    const files = e.dataTransfer.files;
    if (files.length > 0) this.uploadFile(files[0]);
  },

  async uploadFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      this.uploadToast('Only PDF files are supported.', true);
      return;
    }

    const prog = $('uploadProgress');
    const bar = $('uploadBar');
    const status = $('uploadStatus');
    const zone = $('uploadZone');
    if (prog) { prog.style.display = ''; }
    if (zone) { zone.style.display = 'none'; }
    if (bar) { bar.style.width = '100%'; }
    if (status) { status.textContent = `Parsing ${file.name}... (extracting tables & building tree)`; }

    const form = new FormData();
    form.append('file', file);

    try {
      const res = await fetch('/api/upload', { method: 'POST', body: form });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || `Upload failed (${res.status})`);
      }
      const data = await res.json();

      // Add new doc to the select dropdown
      const sel = $('doc');
      if (sel) {
        const opt = document.createElement('option');
        opt.value = data.name;
        opt.textContent = `${data.name.replace(/_/g, ' ')}  (${data.pages}p)`;
        sel.appendChild(opt);
        sel.value = data.name;
      }

      if (prog) prog.style.display = 'none';
      if (zone) zone.style.display = '';
      this.uploadToast(
        `<strong>${h(data.name.replace(/_/g, ' '))}</strong> indexed — ${data.pages} pages, ${data.tables} tables, ${data.tree_nodes} tree nodes`,
        false
      );
    } catch (e) {
      if (prog) prog.style.display = 'none';
      if (zone) zone.style.display = '';
      this.uploadToast(`Upload failed: ${e.message}`, true);
    }
  },

  uploadToast(msg, isError) {
    // Remove any existing toast
    const old = document.querySelector('.upload-toast');
    if (old) old.remove();

    const toast = document.createElement('div');
    toast.className = 'upload-toast';
    if (isError) {
      toast.style.background = 'var(--red-bg)';
      toast.style.borderColor = 'var(--red-border)';
    }
    toast.innerHTML = `
      <div class="toast-icon" style="${isError ? 'background:var(--red)' : ''}">${isError ? '\u2717' : '\u2713'}</div>
      <div class="toast-text">${msg}</div>
      <span class="toast-close" onclick="this.parentElement.remove()">\u00d7</span>
    `;
    const zone = $('uploadZone');
    if (zone) zone.parentElement.insertBefore(toast, zone.nextSibling);
    if (!isError) setTimeout(() => toast.remove(), 8000);
  },
};

/* Helpers */
const $ = id => document.getElementById(id);
const hide = id => { const e = $(id); if (e) e.style.display = 'none'; };
function h(s) { if (!s) return ''; const m={'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}; return String(s).replace(/[&<>"']/g,c=>m[c]); }
async function post(u,b) { const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}); if(!r.ok)throw new Error(`${r.status}`); return r.json(); }
async function get(u) { const r=await fetch(u); if(!r.ok)throw new Error(`${r.status}`); return r.json(); }
function mdTbl(md) {
  if (!md) return '';
  const lines = md.trim().split('\n').filter(l=>l.trim());
  if (lines.length < 2) return `<pre style="font-size:.76rem;">${h(md)}</pre>`;
  let o = '<table>';
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i].trim();
    if (/^\|[\s\-:|]+\|$/.test(l)) continue;
    const cells = l.split('|').filter((_,j,a)=>j>0&&j<a.length-1).map(c=>c.trim());
    const tag = i === 0 ? 'th' : 'td';
    o += '<tr>' + cells.map(c=>`<${tag}>${h(c)}</${tag}>`).join('') + '</tr>';
  }
  return o + '</table>';
}

document.addEventListener('DOMContentLoaded', () => {
  const qi = $('q');
  if (qi) qi.addEventListener('keydown', e => { if (e.key === 'Enter') App.query(); });
  if ($('tree')) App.initTrace();
  // default mode
  if ($('modeSingle')) App.setMode('single');
});
