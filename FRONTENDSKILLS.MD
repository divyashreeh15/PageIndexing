---
name: financial-qa-frontend
description: >
  Generate a professional, production-grade Financial Q&A frontend interface.
  Use this skill whenever the user wants to build, design, or improve a Financial
  Q&A UI, financial chatbot interface, earnings analysis tool, document Q&A panel,
  financial dashboard with query input, or any frontend that involves asking questions
  about financial data (reports, statements, portfolios, market data, filings).
  Trigger even if the user says "financial chat UI", "Q&A for my finance app",
  "interface to query financial docs", or "frontend for my RAG pipeline on financials".
  Covers both standalone pages and embeddable React components. Always use this skill
  before writing any code for a financial Q&A interface — it encodes design tokens,
  layout rules, and component patterns that produce polished, trustworthy results.
---

# Financial Q&A Frontend Skill

Build **trustworthy, information-dense** UIs for querying financial documents and data.
Financial users (analysts, investors, auditors) demand precision, legibility, and confidence signals — not flashy design. This skill encodes patterns that balance professional aesthetics with functional density.

---

## 1. Design Direction

### Aesthetic Identity
- **Tone**: Refined editorial — think Bloomberg Terminal meets modern SaaS. Dark or light themes both work; choose based on user context.
- **Differentiator**: Every visual decision should signal *trust and precision*. Numbers must be legible at a glance. Uncertainty must be expressed honestly.
- **Avoid**: Purple gradients, generic "AI chat bubbles", playful fonts, rounded-everything, consumer-app aesthetics.

### Color Palette (CSS Variables)
```css
/* Dark Theme (preferred for data-dense interfaces) */
--bg-primary:    #0d1117;   /* near-black canvas */
--bg-surface:    #161b22;   /* card / panel backgrounds */
--bg-elevated:   #21262d;   /* input fields, hover states */
--border:        #30363d;   /* subtle separators */
--text-primary:  #e6edf3;   /* primary content */
--text-secondary:#8b949e;   /* labels, metadata */
--text-muted:    #484f58;   /* placeholders, disabled */
--accent:        #1f6feb;   /* primary action, links */
--accent-light:  #388bfd;   /* hover accent */
--positive:      #3fb950;   /* gains, confirmed facts */
--negative:      #f85149;   /* losses, warnings */
--neutral:       #d29922;   /* caution, partial confidence */
--highlight:     rgba(31,111,235,0.12); /* row/token highlight */

/* Light Theme (for report/document interfaces) */
--bg-primary:    #ffffff;
--bg-surface:    #f6f8fa;
--bg-elevated:   #eaeef2;
--border:        #d0d7de;
--text-primary:  #1f2328;
--text-secondary:#656d76;
--text-muted:    #adb5bd;
--accent:        #0969da;
--positive:      #1a7f37;
--negative:      #cf222e;
--neutral:       #9a6700;
```

### Typography
```css
/* Headers: Sharp, authoritative */
font-family: 'IBM Plex Sans', 'DM Sans', sans-serif;

/* Body / Labels: Readable, precise */
font-family: 'Inter', 'Geist', sans-serif;

/* Numbers / Data: Monospaced for alignment */
font-family: 'IBM Plex Mono', 'JetBrains Mono', monospace;

/* Suggested Google Fonts import */
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
```

---

## 2. Layout Architecture

### Core Panels
```
┌─────────────────────────────────────────────────┐
│  HEADER  [Logo] [Document/Context Selector] [...]│
├──────────────┬──────────────────────────────────┤
│              │  ANSWER PANEL                    │
│  SIDEBAR     │  ┌─────────────────────────────┐ │
│  (optional)  │  │ Answer text with citations   │ │
│  - Doc list  │  │ Source snippets / tables     │ │
│  - History   │  │ Confidence indicator         │ │
│  - Filters   │  └─────────────────────────────┘ │
│              │                                  │
│              │  QUERY INPUT BAR                 │
│              │  [___________________________][→]│
└──────────────┴──────────────────────────────────┘
```

### Responsive Breakpoints
- **Desktop (≥1024px)**: Two-column with sidebar + main panel
- **Tablet (768–1023px)**: Collapsed sidebar (icon rail), full-width main
- **Mobile (<768px)**: Stack vertically; sidebar becomes bottom sheet

---

## 3. Component Specifications

### 3.1 Query Input Bar
```
Properties:
- Full-width, bottom-anchored or mid-panel
- Keyboard shortcut: Cmd/Ctrl+Enter to submit
- Character count for long queries
- "Suggested questions" chip row above input (optional)
- Loading state: animated border pulse, disabled submit
- Error state: red border + inline error message

HTML pattern:
<div class="query-bar">
  <div class="suggested-chips"> <!-- optional --> </div>
  <div class="input-row">
    <textarea rows="1" auto-resize placeholder="Ask about revenue, margins, risk factors..."></textarea>
    <button class="submit-btn" aria-label="Submit query">
      <SendIcon />
    </button>
  </div>
</div>
```

### 3.2 Answer Card
```
Structure:
1. ANSWER TEXT      — prose response, well-spaced paragraphs
2. DATA TABLE       — if numerical data returned (right-aligned numbers)
3. SOURCE CITATIONS — collapsible, with page/section references
4. CONFIDENCE BADGE — High / Medium / Low with color coding
5. ACTIONS ROW      — Copy, Share, Thumbs up/down, Follow-up

Confidence Badge colors:
- High   → var(--positive)  + lock icon
- Medium → var(--neutral)   + info icon
- Low    → var(--negative)  + warning icon
```

### 3.3 Data Tables (Financial Numbers)
```css
/* Critical rules for financial tables */
.fin-table td.number {
  font-family: var(--font-mono);
  text-align: right;
  letter-spacing: -0.01em;
}
.fin-table tr:hover { background: var(--highlight); }
.fin-table .positive { color: var(--positive); }
.fin-table .negative { color: var(--negative); }

/* Thousands separators always on */
/* Use Intl.NumberFormat for rendering numbers */
const fmt = new Intl.NumberFormat('en-US', {
  style: 'currency', currency: 'USD',
  notation: 'compact', maximumFractionDigits: 1
});
```

### 3.4 Source Citation Panel
```
Each citation shows:
- Document name + page/section reference
- Highlighted excerpt (max 3 lines)
- Relevance score bar (if available)
- "View in document" link

Collapsed by default; expand on click.
```

### 3.5 Conversation History (Sidebar)
```
- Grouped by date: Today / Yesterday / Last 7 days
- Session preview: first question (truncated at 60 chars)
- Active session highlighted with accent border-left
- Search bar at top of history panel
```

---

## 4. Interaction & Motion

### Principles
- **Purposeful only**: Animate state transitions, not decoration.
- **Fast**: Responses feel instant; use skeleton loaders not spinners.
- **Confidence-building**: Smooth, deliberate motion signals reliability.

### Key Animations
```css
/* Answer streaming: text appears smoothly */
@keyframes fadeSlideIn {
  from { opacity: 0; transform: translateY(4px); }
  to   { opacity: 1; transform: translateY(0); }
}
.answer-chunk { animation: fadeSlideIn 0.15s ease forwards; }

/* Skeleton loader for answer panel */
@keyframes shimmer {
  from { background-position: -200% 0; }
  to   { background-position: 200% 0; }
}
.skeleton {
  background: linear-gradient(90deg,
    var(--bg-surface) 25%,
    var(--bg-elevated) 50%,
    var(--bg-surface) 75%
  );
  background-size: 200% 100%;
  animation: shimmer 1.4s infinite;
  border-radius: 4px;
  height: 1em;
}

/* Query bar focus glow */
.query-bar textarea:focus {
  box-shadow: 0 0 0 2px var(--accent);
  transition: box-shadow 0.2s ease;
}
```

---

## 5. React Component Structure (if using React)

```
FinancialQA/
├── FinancialQA.jsx          ← root, state management
├── components/
│   ├── QueryBar.jsx         ← input + submit
│   ├── AnswerCard.jsx       ← answer + citations + confidence
│   ├── FinTable.jsx         ← formatted financial data tables
│   ├── CitationPanel.jsx    ← source references
│   ├── ConversationSidebar.jsx
│   ├── DocumentSelector.jsx
│   └── SkeletonLoader.jsx
└── hooks/
    └── useFinancialQA.js    ← API calls, state, streaming
```

### State Shape
```javascript
const initialState = {
  query: '',
  conversation: [],        // [{ role, content, citations, confidence, timestamp }]
  isLoading: false,
  activeDocument: null,    // { id, name, type }
  documents: [],
  error: null,
};
```

---

## 6. Accessibility & Trust Signals

### Accessibility (non-negotiable)
- All interactive elements keyboard-navigable (Tab order logical)
- `aria-live="polite"` on answer panel for screen reader streaming
- Minimum contrast: 4.5:1 for body text, 3:1 for large text
- Focus indicators visible and distinct (not removed)
- `role="status"` on loading indicators

### Trust Signals (financial-specific)
- **Data freshness**: Always show "As of [date]" for any figures displayed
- **Source transparency**: Every factual claim linkable to source document
- **Uncertainty language**: Surface model confidence honestly; never fabricate
- **Audit trail**: Query history persistent and exportable
- **Disclaimer footer**: "For informational purposes only. Not financial advice."

---

## 7. Implementation Checklist

Before shipping any Financial Q&A frontend, verify:

- [ ] Numbers rendered with monospace font, right-aligned, thousands-separated
- [ ] Positive/negative values color-coded (green/red)
- [ ] All factual answers have source citations
- [ ] Loading state has skeleton, not spinner
- [ ] Query input auto-resizes; submits on Cmd+Enter
- [ ] Confidence indicator present on each answer
- [ ] Responsive: works on tablet and mobile
- [ ] Disclaimer / "not financial advice" footer present
- [ ] No hardcoded colors — all using CSS variables
- [ ] Keyboard navigation tested end-to-end
- [ ] Error state handled: empty state, API error, no results

---

## 8. Suggested Questions (Seed UX)

Populate the input area with contextual chips on load:
```javascript
const SUGGESTED_QUESTIONS = [
  "What was total revenue in Q3 2024?",
  "How has gross margin trended over the last 4 quarters?",
  "What are the key risk factors mentioned in the 10-K?",
  "Compare EBITDA year-over-year",
  "What guidance was given for next quarter?",
];
```

---

## 9. Quick-Start Templates

### Minimal HTML/CSS/JS (single file, no framework)
→ Use for rapid prototypes or embeddable widgets
→ Structure: `<header>` + `<main class="qa-panel">` + `<footer class="query-bar">`
→ Inline CSS variables; vanilla JS for state

### React (recommended for production)
→ Use Tailwind utility classes sparingly; prefer CSS modules or styled-components
→ Integrate with streaming API responses using `ReadableStream`
→ Use `react-markdown` + `remark-gfm` for rendering answer markdown with tables

### With Anthropic API (Claude-powered)
→ Pass financial document content in system prompt or as `document` blocks
→ Use `claude-sonnet-4-20250514` for best financial reasoning
→ Stream responses with `stream: true` for live answer display
→ Prompt template:
```
System: You are a precise financial analyst assistant. Answer questions strictly
based on the provided documents. Always cite the specific section and page.
Express confidence level as HIGH/MEDIUM/LOW. Never speculate beyond the data.
Format numerical answers in a markdown table when comparing multiple values.
```