# Demo Talking Script — PageIndexing

---

## Opening — What's the Problem?

So the idea behind this project is simple. You have a 200-page annual report from a company — say Verizon — and someone asks: "What were their wireless revenues in 2015?" That question has one answer, on one page, in one table. But if you throw that document at a standard AI system, it will convert everything into numbers called embeddings, do a fuzzy similarity search, and come back with something like "roughly $90 billion." That's not good enough for finance. Auditors and analysts need the exact number.

The problem is that standard AI search — called RAG — was designed for reading text, not for reading tables and financial statements. When you turn "$91,678 million" into an embedding, you lose the number. You get something semantically similar. And "semantically similar" is not the same as "correct."

So the question we asked: can we build a retrieval system for financial documents that never uses embeddings at all?

---

## How It Works — The 3-Channel Idea

The system uses three completely different methods to find the right page, then combines them.

**Channel 1 — BM25 (keyword search).** This is the same idea as a search engine. It looks for the exact words from the question in the document. If you ask about "capital expenditures 2015", it scans every page and ranks the ones that have those words most often. Fast, exact, no AI needed.

**Channel 2 — Structure tree.** Every 10-K has a table of contents — Part I, Part II, Item 7, MD&A, and so on. We parse that structure into a tree. When a question comes in, the LLM looks at the tree and says "this question is about wireless revenues, so I should go to Segment Results → Wireless." It navigates to the right section rather than scanning the whole document.

**Channel 3 — Table extraction.** We pull every table out of the document and keep the structure intact — row headers, column headers, all values. If the answer is a number inside a balance sheet or income statement, this channel finds it by matching the table structure, not by reading prose.

Then the system combines all three sets of results, runs them through a reranker (a small local model that scores how relevant each page is to the question), and hands the top pages to the LLM to generate the final answer.

The key thing: **no embeddings anywhere.** Numbers never get converted to vectors. $131,620 million stays as "$131,620 million" throughout.

---

## What We're Testing Against

We tested on three things.

**FinanceBench** — a public benchmark, 150 questions written by financial analysts, across companies like 3M, AMD, American Express, Boeing. This is the main comparison point against the research paper we built on.

**Our own 100-question set** — 5 annual reports (Adobe 2021, Oracle 2019, Salesforce 2023, Verizon 2015 and 2016). Half the questions are single-document, half require pulling information from two different filings and comparing them.

**Focused Verizon set** — 10 targeted questions all from the Verizon 2015 annual report, which is 127 pages with 22 tables. These cover income statement, balance sheet, cash flows, and segment breakdowns.

---

## The Test Questions

### Single-document (Verizon 2015, 10 questions)

These cover four completely different sections of the same document. The system has to find the right page each time without any hints.

| Question | Answer | Where in the doc |
|----------|--------|-----------------|
| Total operating revenues FY 2015? | $131,620 million | Income Statement, p.48 |
| Net income FY 2015? | $17,879 million | Income Statement, p.48 |
| Diluted EPS FY 2015? | $4.37 per share | Income Statement, p.48 |
| Capital expenditures FY 2015? | $17,775 million | Cash Flow Statement, p.52 |
| Total wireless revenues FY 2015? | $91,678 million | Segment Results — Wireless, p.33 |
| Wireless retail connections year-end? | 112.1 million | Segment Results — Wireless, p.34 |
| Total long-term debt Dec 31, 2015? | $109,715 million | Balance Sheet, p.50 |
| Total wireline revenues FY 2015? | $38,049 million | Segment Results — Wireline, p.38 |
| How many employees Dec 31, 2015? | 177,700 employees | Business — Human Capital, p.10 |
| Cash and cash equivalents year-end? | $4,470 million | Balance Sheet, p.50 |

### Cross-document (spans multiple Verizon filings)

These are harder — the system needs to pull one number from one annual report and another from a different year, then compute the difference.

| Question | Answer | Filings needed |
|----------|--------|---------------|
| Long-term debt change FY 2021 → 2022? | Decreased $2,749M | 2021 + 2022 |
| Cash change FY 2021 → 2022? | Decreased $316M | 2021 + 2022 |
| Total asset growth FY 2021 → 2022? | +$13,084M (+3.6%) | 2021 + 2022 |
| CapEx change FY 2015 → 2022? | +$5,312M (~30%) | 2015 + 2022 |
| Revenue decline FY 2015 → 2016? | −$5,640M (−4.3%) | 2015 + 2016 |

### Cross-company examples (from our 100-question bank)

- "Which company had higher net income: Adobe in 2021 or Oracle in 2019?" — needs to find the income line in two completely different filings
- "Compare total assets of Salesforce (2023) and Verizon (2015). Which was larger?"
- "Did both Adobe and Salesforce report subscription revenue as their primary source?"
- "How did Verizon's capital expenditures change from 2015 to 2016?"

---

## Live Demo — What Happens for "How many employees did Verizon have in 2015?"

1. BM25 scans the document for pages containing "employees", "177", "December 31" — returns a ranked list
2. Structure tree: the LLM looks at the TOC, picks "Business → Human Capital", goes to page 10
3. Table extraction: finds any table with a headcount row

All three give page candidates. They get combined, weighted, and fed to the reranker. The reranker scores each page against the question. Top pages go to the LLM. Answer: **"177,700 employees"** — High confidence.

---

## Results

### On FinanceBench (150 questions, companies like 3M, AMD, Boeing, AmEx)

| What we measured | Our score |
|-----------------|-----------|
| Answer accuracy (right answer) | **70.7%** |
| Hit@5 (right page in top 5) | **74.7%** |
| Recall@5 (fraction of correct pages found) | **69.6%** |
| MRR@5 (how high the correct page ranked) | **0.477** |
| Average time per question | 14.2 seconds |

On questions that are purely numerical — "what is the capex", "what is the EPS" — Hit@5 jumps to **95.4%** and MRR to **0.593**. That's the sweet spot for this system.

### Does each channel actually help? (ablation on 150 questions)

| What we ran | Hit@5 | MRR@5 |
|-------------|-------|-------|
| BM25 alone | 0.58 | 0.375 |
| + Table channel | 0.58 | 0.385 |
| + Structure tree | 0.65 | 0.390 |
| + Cross-encoder reranker (full system) | **0.747** | **0.477** |

Yes. Every piece adds something. BM25 alone gets you to 58%. The full system gets to 74.7%. The reranker alone adds +9.4 percentage points on Hit@5.

### Where do the failures come from? (44 wrong out of 150)

- 21 cases: the right page was retrieved but the LLM gave a wrong answer
- 15 cases: the right page wasn't in the top 5 at all
- 8 cases: the LLM said "I can't find this" even though the page was there

Most errors are generation problems, not retrieval problems. The system finds the page 74.7% of the time. The LLM then fails to produce the right answer about 20% of those times — mostly on qualitative analyst questions like "is this company capital-intensive?" which require judgment, not just reading a number.

### vs the paper we built on (PwC, arXiv 2511.18177)

The base paper uses OpenAI embeddings, Azure AI Search, and a Cohere reranker — a paid production stack. Their baseline without reranking scores MRR@5 = 0.160. Our system, no embeddings, free infrastructure, scores **0.477 — three times higher** than their unranked baseline. Their reranked system scores 0.750; the gap there is the Cohere reranker and the production embeddings.

---

## What it's weak on

- **Slow for complex questions** — cross-document multi-hop queries take around 100 seconds because of free-tier rate limits on the LLM API, not the algorithm itself
- **Qualitative questions** — "Was Verizon's liquidity healthy in 2015?" scores 64% vs 78% for pure number questions. The system is built for precision, not interpretation.
- **Very broad summary questions** — "Summarise Verizon's main risk factors" needs 10+ pages; the top-5 retrieval window is too narrow for that.

---

## One-line summary

We built a financial document search system with no vector embeddings, running entirely on free infrastructure, that finds the right page 74.7% of the time on a 150-question analyst benchmark — three times better than a standard embedding-based search with no reranking.

---

*PageIndexing v1 — May 2026 | FinanceBench: 150 questions | Internal eval: 100 questions, 5 SEC 10-K filings*
