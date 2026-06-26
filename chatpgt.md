Cost is the main tradeoff of summary-based indexing.

What you’re proposing is architecturally strong, but the question becomes:

> “How much semantic processing can I afford at indexing time?”

The good news is:

> Financial RAG is usually much better suited to **expensive indexing + cheap querying** than the reverse.

That’s because:

* documents are indexed once
* queried many times

So spending more at indexing time is often worth it.

---

# Your Current Cost Profile

Right now you already pay for:

| Component        | Cost Type |
| ---------------- | --------- |
| BM25             | cheap     |
| Table extraction | CPU only  |
| Dense embeddings | moderate  |
| Structure tree   | cheap     |
| LLM querying     | expensive |

The most expensive part is usually:

* answer generation
* reranking
* query-time LLM calls

NOT indexing.

---

# Summary Indexing Cost Depends on Granularity

---

# Option 1 — Page Summaries

Example:

* 150-page 10-K
* 1 summary per page

That’s:

```text id="vd4brw"
150 LLM calls
```

Too expensive if done naively.

---

# Option 2 — Chunk Summaries (Better)

Instead:

* chunk by section
* summarize only meaningful chunks

Example:

```text id="qzx3rb"
Revenue discussion
Risk section
Liquidity section
```

Maybe:

```text id="jhy0zu"
40–60 summaries
```

Much cheaper.

---

# Option 3 — Section-Level Summaries (Best Cost/Quality Ratio)

Example:

```text id="g79s86"
Item 7 MD&A
Note 11 Debt
Risk Factors
```

Now:

```text id="o6r7qy"
10–25 summaries/document
```

Very manageable.

This is probably your best first version.

---

# Important Insight

You do NOT need GPT-4-level summaries.

For retrieval indexing:

* concise
* factual
* topic-oriented

is enough.

Even small models work well.

---

# Best Cost Optimization Strategy

# Generate Summaries LOCALLY

Instead of paid APIs.

Use:

* small local LLM
* quantized instruction model

Examples:

| Model               | Good For     |
| ------------------- | ------------ |
| Mistral 7B Instruct | strong       |
| Qwen2.5 7B          | excellent    |
| Phi-3 mini          | lightweight  |
| Llama 3.1 8B        | good balance |

Run once during indexing.

Then store summaries forever.

---

# Why This Is Economically Reasonable

Indexing is:

```text id="q14kr3"
one-time cost
```

Queries are:

```text id="e0egln"
repeated cost
```

So:

* optimize query cost aggressively
* spend more at indexing

This is standard IR system design.

---

# Very Important Hybrid Strategy

You do NOT need summaries everywhere.

Use summaries selectively.

---

# Recommended Architecture (Cost-Aware)

| Layer              | Method                | Cost     |
| ------------------ | --------------------- | -------- |
| BM25               | raw text              | free     |
| Tables             | structured extraction | free     |
| Structure tree     | regex                 | free     |
| Semantic summaries | only major sections   | moderate |
| Embeddings         | summary text only     | cheap    |

This dramatically reduces embedding noise AND cost.

---

# Huge Cost Reduction Trick

# Summarize ONLY Narrative Sections

Do NOT summarize:

* tables
* appendices
* signatures
* legal boilerplate

Only summarize:

* MD&A
* risk discussion
* notes discussion

That cuts indexing cost massively.

---

# Another Strong Idea

# Extractive Summaries Instead of Generative Summaries

Instead of:

```text id="u1ngaf"
LLM writes summary
```

Do:

```text id="mms50q"
top key sentences
```

using:

* TextRank
* BM25 sentence ranking
* MiniLM similarity

This is:

* almost free
* surprisingly effective

Especially for retrieval.

---

# Recommended Practical Setup

If I were building your system:

---

# Keep These Cheap Components

✅ BM25
✅ table extraction
✅ heuristic structure tree

These are excellent already.

---

# Add Semantic Layer Carefully

## Use:

* section summaries
* not page summaries

## Embed:

* summaries
* not raw pages

## Generate summaries:

* locally
* once

---

# Then Query-Time Retrieval

```text id="bx4x7o"
Query
  ↓
BM25 + table + summary embeddings + structure
  ↓
Fusion
  ↓
Retrieve original pages
  ↓
LLM answer
```

This gives:

* better semantics
* lower query cost
* smaller embedding index
* better retrieval quality

---

# Cost Comparison

---

## Current Page Embedding

150 pages:

```text id="9f74q5"
150 embeddings
```

cheap but noisy.

---

## Full LLM Summaries

150 summaries:

```text id="j5xrkx"
expensive
```

possibly overkill.

---

## Section Summaries (Recommended)

15–30 summaries:

```text id="a6us07"
cheap enough
```

and semantically cleaner.

---

# Important Tradeoff

| Strategy          | Retrieval Quality | Cost      |
| ----------------- | ----------------- | --------- |
| Raw pages         | low-medium        | cheap     |
| Chunk embeddings  | high              | moderate  |
| Page summaries    | high              | expensive |
| Section summaries | very high         | efficient |

Section summaries are probably your sweet spot.

---

# Academic Angle

This also becomes a strong thesis point:

> Hierarchical section-level semantic indexing reduces retrieval noise while maintaining low indexing cost for long financial documents.

That’s a meaningful systems contribution.
