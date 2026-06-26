/* PageIndexing — Chat Interface JS
   Multi-turn conversation with memory, evidence panel, session management */

const Chat = {
  sessionId: null,
  doc: '',
  sessions: [],   // [{id, label, turnCount}]
  sending: false,

  // ── Initialize ─────────────────────────────────────────────────────
  init() {
    const sel = document.getElementById('chatDoc');
    if (sel && sel.value) {
      this.doc = sel.value;
    }
    // Restore last session if available
    const saved = sessionStorage.getItem('chat_session_id');
    if (saved) {
      this.sessionId = saved;
      this._restoreSession(saved);
    }
    this._updateSessionList();
  },

  // ── Send message ───────────────────────────────────────────────────
  async send() {
    const input = document.getElementById('chatInput');
    const q = (input.value || '').trim();
    if (!q || this.sending) return;

    this.sending = true;
    document.getElementById('chatSend').disabled = true;

    // Hide welcome
    const welcome = document.getElementById('welcome');
    if (welcome) welcome.style.display = 'none';

    // Add user message to UI
    this._addMessage('user', q);
    input.value = '';
    input.style.height = 'auto';

    // Show thinking indicator
    this._showThinking();

    try {
      const res = await _post('/api/chat', {
        question: q,
        document: this.doc,
        session_id: this.sessionId,
      });

      this._hideThinking();

      // Save session ID
      this.sessionId = res.session_id;
      sessionStorage.setItem('chat_session_id', res.session_id);

      // Add assistant message
      this._addAssistantMessage(res);

      // Update turn count
      this._updateTurnCount(res.turn);

      // Update session list
      this._updateSessionList();

      // Show evidence panel
      if (res.source_pages && res.source_pages.length > 0) {
        this._showEvidence(res);
      }

    } catch (e) {
      this._hideThinking();
      this._addMessage('assistant', `Error: ${e.message}`, 'low');
    } finally {
      this.sending = false;
      document.getElementById('chatSend').disabled = false;
    }
  },

  // ── Ask a quick question ───────────────────────────────────────────
  ask(text) {
    const input = document.getElementById('chatInput');
    if (input) {
      input.value = text;
      this.send();
    }
  },

  // ── Switch document ────────────────────────────────────────────────
  switchDoc(docName) {
    this.doc = docName;
    // Update meta chips
    const sel = document.getElementById('chatDoc');
    const opt = sel ? sel.selectedOptions[0] : null;
    if (opt) {
      const meta = document.getElementById('docMeta');
      if (meta) {
        const text = opt.textContent;
        const match = text.match(/(\d+)p\s*·\s*(\d+)t/);
        if (match) {
          meta.innerHTML = `<span class="dm-chip">${match[1]}p</span><span class="dm-chip">${match[2]}t</span>`;
        }
      }
    }
  },

  // ── New session ────────────────────────────────────────────────────
  newSession() {
    this.sessionId = null;
    sessionStorage.removeItem('chat_session_id');
    const messages = document.getElementById('messages');
    if (messages) {
      messages.innerHTML = '';
      // Re-add welcome
      messages.innerHTML = _welcomeHtml();
    }
    this.hideEvidence();
    this._updateTurnCount(0);
    this._updateSessionList();
  },

  // ── Load a previous session ────────────────────────────────────────
  async loadSession(sid) {
    try {
      const data = await _get(`/api/chat/history/${sid}`);
      this.sessionId = sid;
      sessionStorage.setItem('chat_session_id', sid);

      const messages = document.getElementById('messages');
      if (messages) {
        messages.innerHTML = '';
        const welcome = document.getElementById('welcome');
        if (welcome) welcome.style.display = 'none';

        for (const msg of data.messages) {
          if (msg.role === 'user') {
            this._addMessage('user', msg.content);
          } else {
            this._addAssistantMessage(msg);
          }
        }
      }
      if (data.document) {
        this.doc = data.document;
        const sel = document.getElementById('chatDoc');
        if (sel) sel.value = data.document;
      }
      this._updateTurnCount(data.turn_count);
      this._updateSessionList();
    } catch (e) {
      console.error('Failed to load session:', e);
    }
  },

  // ── Evidence panel ─────────────────────────────────────────────────
  _showEvidence(res) {
    const layout = document.querySelector('.chat-layout');
    const body = document.getElementById('evidenceBody');
    if (!layout || !body) return;

    layout.classList.add('evidence-open');

    const hlParam = (res.highlight_terms || []).length
      ? '?highlight=' + encodeURIComponent(res.highlight_terms.join('||'))
      : '';
    const doc = encodeURIComponent(res.document || this.doc);

    body.innerHTML = (res.source_pages || []).slice(0, 5).map((p, i) => `
      <div class="ev-page-card" style="animation-delay:${i * .08}s" onclick="this.classList.toggle('zoomed')">
        <div class="ev-page-label">
          <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>
          Page ${p}
          ${hlParam ? '<span class="hl-dot"></span>' : ''}
        </div>
        <img class="ev-page-img" src="/api/page/${doc}/${p}${hlParam}" loading="lazy" alt="Page ${p}">
      </div>
    `).join('');
  },

  hideEvidence() {
    const layout = document.querySelector('.chat-layout');
    if (layout) layout.classList.remove('evidence-open');
  },

  // ── Internal: add user message bubble ──────────────────────────────
  _addMessage(role, text) {
    const container = document.getElementById('messages');
    if (!container) return;

    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const div = document.createElement('div');
    div.className = `msg ${role}-msg`;

    if (role === 'user') {
      div.innerHTML = `
        <div class="msg-avatar">You</div>
        <div class="msg-body">
          <div class="msg-content">${_h(text)}</div>
          <div class="msg-time">${timeStr}</div>
        </div>
      `;
    } else {
      div.innerHTML = `
        <div class="msg-avatar">◈</div>
        <div class="msg-body">
          <div class="msg-content">${_h(text)}</div>
          <div class="msg-time">${timeStr}</div>
        </div>
      `;
    }

    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  },

  // ── Internal: add rich assistant message ───────────────────────────
  _addAssistantMessage(res) {
    const container = document.getElementById('messages');
    if (!container) return;

    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const confClass = { high: 'conf-high', medium: 'conf-medium', low: 'conf-low' }
      [(res.confidence || '').toLowerCase()] || 'conf-low';

    const figs = (res.key_figures || []).map(f =>
      `<span class="msg-fig">${_h(f)}</span>`
    ).join('');

    const srcBtns = (res.source_pages || []).slice(0, 6).map(p =>
      `<button class="msg-source-btn" onclick="Chat._showEvidence({source_pages:[${p}],highlight_terms:${JSON.stringify(res.highlight_terms||[])},document:'${_h(res.document || Chat.doc)}'})">p.${p}</button>`
    ).join('');

    const div = document.createElement('div');
    div.className = 'msg assistant-msg';
    div.innerHTML = `
      <div class="msg-avatar">◈</div>
      <div class="msg-body">
        <div class="msg-content">
          <div class="msg-conf ${confClass}">${(res.confidence || '?').toUpperCase()}</div>
          <div>${_h(res.answer || res.content || 'No answer generated.')}</div>
          ${figs ? `<div class="msg-figures">${figs}</div>` : ''}
          ${srcBtns ? `<div class="msg-sources">${srcBtns}</div>` : ''}
        </div>
        <div class="msg-time">${timeStr}</div>
      </div>
    `;

    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  },

  // ── Internal: thinking animation ───────────────────────────────────
  _showThinking() {
    const container = document.getElementById('messages');
    if (!container) return;

    const div = document.createElement('div');
    div.className = 'msg-thinking';
    div.id = 'thinkingMsg';
    div.innerHTML = `
      <div class="msg-avatar" style="background:var(--bg-surface);border:1px solid var(--border);color:var(--text-secondary);width:30px;height:30px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:.7rem;font-weight:700;">◈</div>
      <div>
        <div class="thinking-dots"><span></span><span></span><span></span></div>
        <div class="thinking-label">
          Searching
          <div class="thinking-channels">
            <span class="th-ch th-bm25">BM25</span>
            <span class="th-ch th-tree">Tree</span>
            <span class="th-ch th-tbl">Tables</span>
          </div>
        </div>
      </div>
    `;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  },

  _hideThinking() {
    const el = document.getElementById('thinkingMsg');
    if (el) el.remove();
  },

  // ── Internal: update turn counter ──────────────────────────────────
  _updateTurnCount(n) {
    const el = document.getElementById('turnCount');
    if (el) {
      el.textContent = n > 0 ? `Turn ${n}` : '';
    }
  },

  // ── Internal: session list ─────────────────────────────────────────
  _updateSessionList() {
    const list = document.getElementById('sessionList');
    if (!list) return;

    // We track sessions locally from what we know
    if (this.sessionId) {
      const existing = this.sessions.find(s => s.id === this.sessionId);
      const msgs = document.querySelectorAll('.msg.user-msg');
      const firstQ = msgs.length > 0
        ? msgs[0].querySelector('.msg-content')?.textContent?.slice(0, 40) || 'Chat'
        : 'New chat';
      const turnCount = msgs.length;

      if (existing) {
        existing.label = firstQ;
        existing.turnCount = turnCount;
      } else {
        this.sessions.unshift({ id: this.sessionId, label: firstQ, turnCount });
      }
    }

    list.innerHTML = this.sessions.map(s => `
      <div class="session-item ${s.id === this.sessionId ? 'active' : ''}"
           onclick="Chat.loadSession('${s.id}')">
        <span class="si-icon">◈</span>
        <span class="si-label">${_h(s.label)}</span>
        <span class="si-count">${s.turnCount}</span>
      </div>
    `).join('');
  },

  // ── Internal: restore session on page load ─────────────────────────
  async _restoreSession(sid) {
    try {
      const data = await _get(`/api/chat/history/${sid}`);
      if (data.messages && data.messages.length > 0) {
        const welcome = document.getElementById('welcome');
        if (welcome) welcome.style.display = 'none';

        for (const msg of data.messages) {
          if (msg.role === 'user') {
            this._addMessage('user', msg.content);
          } else {
            this._addAssistantMessage(msg);
          }
        }
        if (data.document) {
          this.doc = data.document;
          const sel = document.getElementById('chatDoc');
          if (sel) sel.value = data.document;
        }
        this._updateTurnCount(data.turn_count);

        // Add to session list
        const firstQ = data.messages.find(m => m.role === 'user');
        this.sessions.push({
          id: sid,
          label: firstQ ? firstQ.content.slice(0, 40) : 'Chat',
          turnCount: data.turn_count,
        });
        this._updateSessionList();
      }
    } catch (e) {
      // Session expired or not found — start fresh
      this.sessionId = null;
      sessionStorage.removeItem('chat_session_id');
    }
  },
};


/* ── Helpers ──────────────────────────────────────────────────────────── */

function _h(s) {
  if (!s) return '';
  const m = {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'};
  return String(s).replace(/[&<>"']/g, c => m[c]);
}

async function _post(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(err.detail || `Request failed (${r.status})`);
  }
  return r.json();
}

async function _get(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status}`);
  return r.json();
}

function _welcomeHtml() {
  return `
    <div class="chat-welcome" id="welcome">
      <div class="welcome-icon">
        <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" stroke-width="1.2">
          <path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"/>
        </svg>
      </div>
      <h2>Financial Document Chat</h2>
      <p>Ask questions with full conversation memory. Follow-ups understand context from previous answers.</p>
      <div class="welcome-features">
        <div class="wf-item">
          <span class="wf-icon">◈</span>
          <div>
            <strong>Multi-turn memory</strong>
            <span>References like "that number" or "compare it to..." resolve from history</span>
          </div>
        </div>
        <div class="wf-item">
          <span class="wf-icon">◈</span>
          <div>
            <strong>3-channel retrieval</strong>
            <span>BM25 + Structure Tree + Tables — every turn</span>
          </div>
        </div>
        <div class="wf-item">
          <span class="wf-icon">◈</span>
          <div>
            <strong>Page citations</strong>
            <span>Every answer cites exact source pages from the PDF</span>
          </div>
        </div>
      </div>
    </div>
  `;
}


/* ── Init ─────────────────────────────────────────────────────────────── */

document.addEventListener('DOMContentLoaded', () => {
  Chat.init();
});
