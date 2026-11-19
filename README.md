# NTSB Accident Report Analyzer

A data engineering project with an LLM layer: ingest NTSB aviation accident data through a
medallion pipeline (Spark + Python, Parquet/Delta), use an LLM to extract structured fields from
report narratives, evaluate that extraction against the NTSB's own coded causes, and answer
questions like *"What causes most accidents in single-engine planes during landing?"* with
cited, linked reports.

> Status: scaffolding only. Nothing is implemented yet.

## Architecture

| Layer | What it holds |
|---|---|
| **Bronze** | NTSB `avall.mdb` tables exported unchanged to Parquet/Delta, with ingest metadata |
| **Silver** | Typed, deduplicated tables joined on `(ev_id, Aircraft_Key)`; decoded and rolled-up finding codes; LLM extractions |
| **Gold** | One row per accident/aircraft with coded + extracted fields and a report link; cause aggregates; eval metrics |

- **Extraction:** the LLM reads the **factual narrative only** (`narr_accp`). The probable-cause
  text (`narr_cause`) and all NTSB coded fields are never shown to the model, because they are
  derived from the same findings the eval scores against.
- **Eval:** accuracy and a confusion matrix for phase of flight; per-category precision/recall for
  multi-label causes, scored separately for causes vs. contributing factors.
- **Q&A:** a Streamlit app. Counts come from the gold tables (pandas), and the model only plans the
  query and writes the answer, citing NTSB numbers linked to their reports. The model provider is
  switchable (`NTSB_LLM_PROVIDER=anthropic|ollama`).

Scope for v1: accidents from 2008 onward (one consistent findings coding system).

## Layout

```
src/ntsb/{bronze,silver,gold}/   Spark jobs
src/ntsb/llm/                    extraction, output schema, prompts, model providers
src/ntsb/eval/                   metrics
src/ntsb/qa/                     question planner + answer writer
app/streamlit_app.py             Q&A UI
conf/{local,databricks}.yaml     environment config
notebooks/                       Databricks entry points (later)
tests/                           pytest
```

## Setup

```bash
pip install -e ".[dev]"
pytest
```

Requires Java 17 (Spark) and `mdbtools` (reads the NTSB Access database). On macOS:
`brew install openjdk@17 mdbtools`, then set `JAVA_HOME` to
`/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home` (Homebrew doesn't link it).
Data files are downloaded at run time and are not committed.
