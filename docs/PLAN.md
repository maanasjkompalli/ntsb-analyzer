# NTSB Accident Report Analyzer: Plan

## Context
A portfolio/interview project: ingest NTSB aviation accident data through a Databricks medallion pipeline (Spark + Python, Parquet/Delta), use Claude to extract structured fields from report narratives, measure that extraction against the NTSB's own coded fields, and answer natural-language questions with cited, linked reports. See `docs/DECISIONS.md` for the reasoning behind each choice.

## Step 0: Access (done)
- `data.ntsb.gov` reachable from the cloud dev environment. Locally, no setup needed.

## Data source
NTSB `avall.mdb` (Access DB, monthly-refreshed, 2008→present; `Pre2008.mdb` holds older data). Key tables: `events` (date, location, `wx_cond_basic` VMC/IMC, weather details), `aircraft` (`acft_category`, `num_eng`, make/model), `narratives` (`narr_accp` factual narrative, `narr_accf` summary or analysis, `narr_cause` probable cause), `Findings` (coded causes, `cause_factor` C/F), `Events_Sequence` (occurrence + phase-of-flight codes), plus code dictionary tables.
**v1 scope: 2008+ accidents only.** That era uses one consistent findings coding system; pre-2008 uses a different system (see normalization).

## Layers
**Bronze** (`bronze.*`): download zip → land it in the `/Volumes/ntsb/bronze/raw/` Volume under a dated name (D-31) → read each table with `access-parser` (pure Python, works locally and on Databricks serverless) → Spark writes raw Parquet/Delta, unchanged, plus `_ingest_ts` and `_source_file`. Re-runs are idempotent per monthly file.

**Silver** (`silver.*`): typed, deduped, joined on `ev_id`/`Aircraft_Key`.
- `silver.events`, `silver.aircraft`, `silver.narratives`
- `silver.findings_normalized`: what "normalize the codes" means here:
  1. **Decode:** findings are stored as numeric hierarchical codes (e.g. a 10-digit code whose leading digits mean Aircraft / Personnel / Environment / Organizational / Not determined, then subsystem, then specific issue). Join to the NTSB code dictionary so each row carries readable text at every level.
  2. **Roll up:** add a coarse category (e.g. `pilot_skill`, `aircraft_powerplant`, `weather`, `maintenance`) by truncating the hierarchy. Hundreds of leaf codes are too sparse to compare or chart directly.
  3. **Separate cause from factor:** keep the `C` (cause) vs `F` (contributing factor) flag, since the eval and the Q&A treat them differently.
  4. **Map to the extraction vocabulary:** phase-of-flight and weather codes are mapped to the exact label set the LLM must choose from, so both sides of the eval use one vocabulary.
  5. (Later, if pre-2008 data is added) crosswalk the old cause/factor code system into the same categories.
- `silver.extractions`: LLM output (below).

**Gold** (`gold.*`):
- `gold.accident_facts`: one row per accident/aircraft with NTSB-coded fields, LLM-extracted fields, normalized causes, and a **`report_url`** (CAROL report link built from the NTSB number; exact URL format verified once access is granted).
- `gold.cause_stats`: pre-aggregated counts by phase × engine count × category × weather.
- *(Phase 2)* `gold.narrative_chunks` + embeddings + FAISS index for semantic search.
- `gold.eval_*`: metrics tables.

## LLM extraction: how "Claude reads each narrative" fits the stack
It's a Spark job between silver and gold, not a separate system:
1. Read `silver.narratives` (one row per accident). **Input = `narr_factual` only:** `narr_accp`, or `narr_accf` only when `narr_accp` is empty (D-38).
   - **Leakage rule (user requirement):** `narr_cause` (probable-cause text) and all NTSB coded fields are off limits for extraction and eval, since they're derived from the same findings we score against. Enforced by a fixed input-column list in the extraction job + a unit test that fails if `narr_cause` or any coded field reaches the prompt.
   - Silver adds `leak_flag` on `narr_factual` rows containing probable-cause or findings language (e.g. "probable cause", "the NTSB determines", "contributing to the accident was"). The eval reports metrics for all rows and with flagged rows excluded.
   - `narr_cause` may still be shown in the Q&A app as context for a cited report.
2. For each row, send the factual narrative text to Claude with a fixed prompt and a **JSON schema** (structured output): `phase_of_flight` (enum), `weather_condition` (VMC/IMC/unknown), `engine_count`, `contributing_factors` (list of enum categories + short evidence quote), `confidence`.
3. Calls run from Spark using a pandas UDF with concurrency limits and retries, or the Anthropic Message Batches API for the bulk run (cheaper, asynchronous).
4. Write results to `silver.extractions` with `model`, `prompt_version`, and `input_hash`. Unchanged narratives are skipped on re-runs, and prompt versions can be compared side by side.
5. Start on a stratified sample (~1–2k accidents) to tune the prompt cheaply, then run the full set.

## Eval
Join `silver.extractions` to the normalized NTSB codes on `ev_id`:
- Single-label fields (phase, weather, engine count): accuracy + per-class precision/recall.
- **Confusion matrix (phase of flight):** rows = NTSB phase, columns = Claude phase. The diagonal is agreement. Off-diagonal cells show *which* phases get confused (e.g. approach vs landing, takeoff vs initial climb). This separates real model errors from ambiguous boundaries in the taxonomy, and tells you whether to fix the prompt or merge classes.
- Multi-label causes: per-category precision/recall/F1 vs NTSB findings, scored separately for causes vs factors.
- Join grain: `(ev_id, Aircraft_Key)`, so multi-aircraft events (e.g. midair collisions) don't cross-attach one aircraft's findings/engine count to the other. Event-level fields (weather, date) join on `ev_id` only.
- Visuals: confusion-matrix heatmap + per-category precision/recall bar chart, shown in the Streamlit app's "Eval" tab.
- Error sample: 50 disagreements written to a table for manual review. Sometimes the NTSB coding, not the model, is the odd one out.

## Q&A ("What causes most accidents in single-engine planes during landing?")
A source-controlled **Streamlit app** in the repo (`app/`), separate from the Spark jobs:
1. The model turns the question into filters (`num_eng=1`, `phase='landing'`, aircraft category) and an intent (rank causes), validated against a JSON schema.
2. pandas (+ pyarrow) loads the gold Parquet files once at app start (cached with `st.cache_data`) and filters/groups to compute the ranking. The numbers come from data, not the LLM. Spark does all pipeline work; the app only reads small, pre-aggregated gold files, so it starts instantly with no JVM. No DuckDB.
3. Pick representative accidents per top cause straight from the filtered gold rows (e.g. most recent / most complete narratives), each with its NTSB number + link. No vector search in v1.
   - *Phase 2:* embeddings (sentence-transformers) + a FAISS similarity index over narrative chunks, for free-text questions the codes don't capture ("distracted by a passenger").
4. The model writes the answer, citing NTSB numbers, **each linked to its report_url**. The UI also shows a cause-ranking chart and the source table.

**Model providers (switchable via `NTSB_LLM_PROVIDER=anthropic|ollama`):** one `LLMProvider` interface (`complete_json(prompt, schema)`), with an `AnthropicProvider` (default, Claude via the Python SDK, key from env/secret, never committed) and an `OllamaProvider` (local model, e.g. a Llama/Qwen 7–8B). The same interface is used by the extraction job, so the eval can also compare local vs Claude extraction quality, which is a strong interview talking point.

**Offline mode:** the Q&A works with no internet once (a) gold Parquet is built, (b) the Ollama model was downloaded beforehand (plus the embedding model, once phase 2 exists). Still needs internet: NTSB ingestion, the Anthropic provider, and opening the report links themselves.

## Repo layout
```
ntsb-analyzer/
  src/ntsb/{bronze,silver,gold}/   # Spark jobs (Python)
  src/ntsb/llm/{extract.py,schema.py,prompts/}
  src/ntsb/eval/metrics.py
  src/ntsb/qa/{planner.py,answer.py}
  src/ntsb/llm/providers/{base.py,anthropic.py,ollama.py}
  app/streamlit_app.py              # Q&A UI (pandas over gold Parquet)
  conf/{local,databricks}.yaml
  notebooks/                        # Databricks entry points (later)
  databricks.yml                    # Asset Bundle: jobs for each layer (later)
  tests/                            # pytest + local SparkSession on fixture rows
```

## Verification
- Unit tests on a local SparkSession with a handful of fixture rows (decode/rollup, URL builder, metrics math).
- Row-count reconciliation bronze → silver → gold.
- Eval run on the sample produces metrics + confusion matrix; spot-check 20 cited links resolve to the right report.
- End-to-end: the example question returns a ranked answer with working links.

## Decisions
- **Spark runs locally first** (PySpark + Delta Lake, `bronze/silver/gold` as local catalogs/paths mirroring Unity Catalog `catalog.schema.table` naming). Jobs take a `--env local|databricks` config so moving to Databricks is just a config change + `databricks.yml` Asset Bundle, done later.
- **LLM:** Anthropic default + Ollama, switchable. The Anthropic API key is read from the `ANTHROPIC_API_KEY` env var (or a local `.env`, gitignored) and is never committed. Ollama runs on the user's machine.
- **UI:** Streamlit.
- **Git:** private GitHub repo `maanasjkompalli/ntsb-analyzer`, default branch `main`.
- **Commit workflow (user rule):** commits are **atomic**: one logical change each (e.g. "scaffold", "bronze ingest", "findings decode", "phase mapping", "extraction schema"...), with its own tests where applicable, and each commit leaves the repo working. **Before every commit:** stage only that change, show the user `git diff --staged` (plus the proposed commit message), and **wait for explicit approval**. No commit without a yes, and approving one commit doesn't approve the next. Large generated or data files (Parquet, `.mdb`, indexes) are gitignored and never committed.

## Build order
1. ~~Network access + repo scaffold + tests harness~~ (done). Local Spark/Delta setup.
2. Bronze ingest of `avall.mdb` with `access-parser` (verify it against the real file on Databricks first; D-28). Build it locally against `tests/fixtures/` (D-29).
   Then a minimal `databricks.yml` bundle with a bronze task, run on the full data (D-32). Each later step adds its task to the same job.
3. Silver tables + code normalization (inspect the actual dictionary tables first).
4. Extraction on a ~1–2k sample → eval metrics + confusion matrix.
5. Gold tables + report URLs.
6. Streamlit Q&A app with both providers.
7. Full extraction run, README with architecture diagram + eval results.
8. *(Phase 2)* Embeddings + FAISS semantic search.
