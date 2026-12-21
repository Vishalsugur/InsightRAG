[README.md](https://github.com/user-attachments/files/36650846/README.md)
# InsightRAG: an agentic RAG data analyst

Ask business questions in plain English. InsightRAG gets the **numbers** from your
database with SQL and the **reasons** from your documents with hybrid retrieval, then
answers with citations, the SQL it ran, and a chart.

> Example: **"Which region's revenue dropped the most from Q2 to Q3 2025, and why?"**
>
> The West region dropped the most. Its revenue fell in August while the other regions
> grew, because a flood at the Reno distribution center (Aug 4-29) stopped replenishment
> to all four West stores [02_incident_report_reno_dc_outage.md].
> *(illustrative answer; shown with the SQL behind every number, the source passages, and a chart)*

Most text-to-SQL demos can say *what* happened and most RAG demos can quote a document.
InsightRAG combines both in one agent: it decides when to query data, when to search
documents, and how to join the two into an explanation.

**100% free to run:** open-source models via the Groq free tier (or fully local with
Ollama), local embedding models, and SQLite or a free Postgres database.

---

## Features

- **Agentic workflow with LangGraph:** a reason, act and observe loop with tools, a step
  budget, error recovery (fixes and retries failed SQL) and memory for follow-up questions.
- **Text-to-SQL, read-only by design:** queries are validated (single `SELECT`/`WITH`
  only) *and* run in a read-only transaction, so the agent can never modify data.
- **Hybrid RAG:** BM25 keyword search plus vector search (pgvector), merged with
  reciprocal rank fusion and reranked by a cross-encoder.
- **Works with any data:** upload CSV, Excel, PDF, Word or Markdown. Tables are profiled
  automatically into a **data dictionary** (types, ranges, example values) that the agent
  reads, so no hand-written schema descriptions are needed.
- **Charts:** the agent can call a charting tool (Plotly) when a trend or comparison
  is clearer as a picture.
- **Evaluation built in:** a 15-question test set with answer keys computed from the data,
  measuring answer accuracy, retrieval hit rate, tool errors, latency and (optionally)
  RAGAS faithfulness.
- **Production touches:** FastAPI backend, Streamlit UI, Docker Compose with pgvector,
  GitHub Actions CI, LangSmith tracing and swappable LLM providers.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI / FastAPI / CLI]
    UI --> G

    subgraph G[LangGraph agent]
        A[Agent node: LLM with tools] -->|tool calls| T[Tool node]
        T -->|results or errors| A
    end

    T --> S1[list_tables / describe_table]
    T --> S2[run_sql: read-only]
    T --> S3[search_docs: hybrid RAG]
    T --> S4[make_chart: Plotly]

    S1 --> DD[(Auto data dictionary)]
    S2 --> DB[(SQL tables: Postgres or SQLite)]
    S3 --> BM[BM25 keywords] & VS[(pgvector embeddings)]
    BM & VS --> RRF[Reciprocal rank fusion] --> RR[Cross-encoder reranker]

    ING[Ingestion: CSV, Excel, PDF, DOCX, MD] --> DB & DD & VS
```

| Layer | Tech |
|---|---|
| Agent orchestration | LangGraph (`StateGraph`, `ToolNode`, checkpointer memory) |
| LLM | Any LangChain chat model: Groq (`openai/gpt-oss-120b`, free tier) by default, Ollama (`qwen3:8b`) locally, or Gemini |
| Embeddings and reranker | fastembed (ONNX): `BAAI/bge-small-en-v1.5`, `ms-marco-MiniLM-L-6-v2` |
| Storage | PostgreSQL + pgvector (Neon / Supabase / Docker), or SQLite + a local vector file |
| RAG plumbing | LangChain text splitters, retrievers and vector stores, `rank-bm25` |
| Serving | FastAPI, Streamlit |
| Evaluation | Custom metrics + RAGAS, pytest |
| Ops | Docker Compose, GitHub Actions, LangSmith tracing |

## Quickstart (free, about 5 minutes)

**1. Install** (Python 3.10+)

```bash
git clone https://github.com/<your-username>/InsightRAG.git
cd InsightRAG
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

**2. Get a free LLM key.** Create a key at [console.groq.com/keys](https://console.groq.com/keys), then:

```bash
cp .env.example .env
# open .env and paste your key into GROQ_API_KEY=
```

**3. Load the demo data and start the app**

```bash
insightrag demo                       # generates + indexes the BrightCart retail demo pack
streamlit run app/streamlit_app.py    # opens http://localhost:8501
```

The first run downloads the small embedding and reranker models (about 130 MB).
Everything is stored in `.insightrag/` (a SQLite file plus vectors), and you can delete
that folder anytime.

### Use Postgres + pgvector (recommended for the "production" setup)

Create a free database on [Neon](https://neon.tech) or [Supabase](https://supabase.com)
(both include pgvector), copy its connection string, and set it in `.env`:

```bash
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST/DBNAME?sslmode=require
```

Then run `insightrag demo` again. Or run Postgres locally with Docker: `docker compose up --build`.

### Run fully offline with Ollama

```bash
ollama pull qwen3:8b       # about 5 GB, runs on a 16 GB laptop
# in .env:
LLM_PROVIDER=ollama
LLM_MODEL=qwen3:8b
```

## Usage

**Web app:** `streamlit run app/streamlit_app.py`. Load the demo or upload your own
files, then chat. Every answer has a "How I got this" panel showing the SQL queries,
result tables and source passages.

**CLI**

```bash
insightrag ask "Why did Apparel returns spike in April 2025?" --sql
insightrag chat                        # multi-turn, remembers context
insightrag ingest ./my_data ./reports  # your own CSV/Excel files and documents
```

**REST API**

```bash
uvicorn insightrag.api:app --reload    # docs at http://localhost:8000/docs
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Which store had the highest revenue in Q4 2025?"}'
```

## The demo dataset: BrightCart Retail

A fictional retailer with 16 stores in 4 regions, 30 products in 5 categories, and a
full year (2025) of daily sales (~138k rows), returns and promotions, plus 9 business
documents: incident reports, meeting notes, memos and a promotions calendar.

The data is synthetic but has **planted causes**. Events described in the documents
leave a measurable mark in the numbers, so the "why" behind each anomaly is known:

| What the data shows | Why (found in the documents) |
|---|---|
| West revenue roughly halves in August | Reno distribution center flood (Aug 4-29) |
| Loomcraft jeans returns jump ~7x in spring | Sizing defect in a production batch |
| Electronics volume ~2.5x in late November | "Holiday Tech Days" 25% off promotion |
| Home revenue flat while units rise from October | Price-match program vs competitor ValueNest |
| East sales near zero Feb 10-12 | Winter storm closed stores |
| South grows in H2 | New Austin Lakeline store opened June 15 |

This makes the evaluation trustworthy: it tests whether the agent finds the real cause,
not just a plausible-sounding one.

## Evaluation

```bash
insightrag eval                 # all 15 questions
insightrag eval --delay 20      # spread requests out on free-tier rate limits
insightrag eval --ragas         # + RAGAS faithfulness (pip install -e ".[eval]")
```

The eval set (`eval/retail_questions.yaml`) has three types of questions:
**data** (pure SQL), **docs** (pure retrieval) and **hybrid** (numbers + reasons).
Answer keys are computed by running reference SQL against the generated data, so they
always match. Each run writes a Markdown and JSON report to `eval/results/`.

| Metric | What it measures |
|---|---|
| Answer accuracy | Answer contains the right number (within 2%), entity and key facts |
| Retrieval hit rate | `search_docs` retrieved the document that holds the answer |
| Tool error rate | Share of questions where a tool call failed (e.g. bad SQL) |
| Avg steps / latency | Agent efficiency |
| RAGAS faithfulness | Is every claim supported by the retrieved context? |

**Results:** run `insightrag eval` and paste the summary table from
`eval/results/eval-*.md` here, ideally comparing two setups (for example
reranker on vs `RERANKER_MODEL=none`, or Groq vs Ollama).

## Tests

```bash
pytest -q
```

48 tests run fully offline (a scripted fake LLM, hash-based embeddings and SQLite), so
CI needs no API keys. They cover the data generator's planted events, SQL safety, hybrid
retrieval, the agent loop (tool use, SQL error recovery, step budget, follow-up memory),
eval scoring and the API.

## Project structure

```
insightrag/
  agent.py        LangGraph agent: graph, system prompt, step budget
  tools.py        list_tables, describe_table, run_sql, search_docs, make_chart
  retrieval.py    Hybrid retriever: BM25 + vectors, RRF, cross-encoder reranking
  knowledge.py    Storage: SQL tables, doc chunks, pgvector / local vectors, ingestion
  profiling.py    Automatic data dictionary
  sql_guard.py    Read-only SQL validation
  loaders.py      CSV / Excel / PDF / DOCX / Markdown loaders
  evaluation.py   Eval runner and metrics (+ optional RAGAS)
  service.py      Analyst: the high-level API used by the UI, API, CLI and evals
  api.py          FastAPI backend
  cli.py          Command line
  demo/           BrightCart data generator + business documents
app/streamlit_app.py
eval/retail_questions.yaml
tests/
```

## Design decisions

- **Why an agent instead of a fixed pipeline?** Questions vary: some need only SQL, some
  only documents, some several queries plus a search. A tool-calling loop lets the model
  choose, and the step budget keeps cost and latency bounded.
- **Why hybrid retrieval?** Business documents are full of exact names (store names,
  suppliers, incident IDs) that embeddings handle poorly and BM25 handles well, while
  embeddings catch paraphrases. RRF merges them without score calibration; the
  cross-encoder then reorders the short list precisely.
- **Why profile the data automatically?** It makes the agent work on any dataset and
  gives the LLM value examples (e.g. region names), which reduces SQL errors.
- **Why synthetic data with planted causes?** Ground truth for "why" questions is
  normally unknowable; planting it makes the evaluation meaningful.

## Roadmap

- Query rewriting and a self-check node that verifies numbers before answering
- Compare chunking strategies and embedding models in the eval report
- Python (pandas) analysis tool in a sandbox for statistics beyond SQL
- Deploy the demo (Hugging Face Spaces / Render) with a public link

## License

MIT
