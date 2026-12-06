# NTSB Accident Report Analyzer

An analysis pipeline for NTSB aviation accident data. It ingests the NTSB's accident database
through a Spark medallion pipeline (bronze → silver → gold), uses Claude to extract structured
fields from each accident's factual narrative, **measures that extraction against the NTSB's own
coded findings**, and answers questions like *"What causes most accidents in single-engine planes
during landing?"* with numbers computed from the data and citations linked to the NTSB reports.

Scope: US civil aviation accidents and incidents from 2008 on (about 31,500 events, 32,100 aircraft),
from the NTSB's monthly `avall.mdb` release. Every design choice is recorded with its reasoning
and the numbers behind it in [`docs/DECISIONS.md`](docs/DECISIONS.md) (cited below as D-NN).

## Architecture

```mermaid
flowchart LR
    src["NTSB avall.zip<br/>(monthly Access DB)"] -->|download, SHA-256 dedupe| raw["Volume<br/>avall_YYYY-MM-DD.zip"]
    raw -->|access-parser| bronze["bronze.*<br/>20 tables, as is"]
    bronze -->|clean, type, check, decode| silver["silver.*<br/>events, aircraft, narratives,<br/>findings_normalized, flight_phase"]
    silver -->|stratified 1,500| sample["silver.extraction_sample"]
    sample -->|narrative text only| claude(["Claude Haiku 5.5"])
    claude --> ext["silver.extractions"]
    ext -->|graded against NTSB labels| eval["gold.eval_*"]
    silver --> gold["gold.accident_facts<br/>gold.cause_stats"]
    ext --> gold
    gold -->|Parquet export| app["Streamlit app<br/>(pandas)"]
    eval -->|Parquet export| app
```

Two Databricks jobs (Asset Bundle, serverless):

| Job | Tasks | When |
|---|---|---|
| `ntsb-pipeline` | bronze → silver → gold → export | monthly; free |
| `ntsb-extraction` | sample → extract → eval → export | on demand; extraction costs money per row |

## The process, step by step

### 1. Raw: land the source file
`ntsb.bronze.raw` downloads the NTSB's `avall.zip` and lands it unchanged in a Unity Catalog
Volume under a dated name. A file identical (by SHA-256) to one already landed is not stored again.
Every downstream table can be traced to, and rebuilt from, the exact file it came from (D-31, D-35).

### 2. Bronze: every table, as is
The NTSB publishes only a Microsoft Access database. `access-parser` (pure Python) reads all 20
tables, locally and on Databricks serverless alike (D-28, D-30). Each is written to Delta with an
explicit schema, Delta-safe column names, and `_ingest_ts` / `_source_file`. The monthly file is
a full snapshot, so tables are overwritten, which makes re-runs idempotent; an ingest log records
each file once all its tables are written, so a file already ingested is skipped and a run that
failed partway is retried (D-33, D-36).

### 3. Silver: clean, check, and build both sides of the eval
Silver does not quietly fix data. It trims text, turns blanks into nulls, parses dates
(timestamps as wall-clock `TimestampNTZ`), and **fails the run** on a duplicate key, an
unparseable date or an unexpected code, since a surprise in the source should stop the pipeline
rather than reach gold. Every table is reconciled with bronze by row count along an independent
path before anything is written (D-39, D-43). It builds two things that must stay apart:

- **The model's input** (`silver.narratives.narr_factual`): the factual narrative `narr_accp`, or
  the short summary `narr_accf` only when `narr_accp` is empty (4,211 rows). When `narr_accp` has
  text, `narr_accf` is the NTSB's analysis, close to the answer key, and is never used; the rule is
  enforced in code and tested (D-38). `leak_flag` marks the 1.2% of narratives that quote a
  conclusion ("the probable cause...") so the eval can report results without them (D-40).
- **The answer key**, the NTSB's own coding, decoded into the same vocabulary the model answers in:
  - findings: 10-digit hierarchical codes decoded through the data dictionary, rolled up into
    16 cause categories (thousands of leaf codes are too sparse to compare), with the cause /
    factor role, which the NTSB recorded only for 2008-2020 (D-41);
  - phase of flight: the phase of each aircraft's *defining event*, mapped to 12 labels (D-42);
  - weather: VMC / IMC / unknown, where "unknown" (the investigator said so) differs from null
    (nothing recorded) (D-42).

### 4. Sample: 1,500 aircraft, stratified
A random sample would mirror the data, which is lopsided (7,916 aircraft in `landing × VMC`, 32
uncontrolled descents in all), leaving rare classes unscorable. The sample is stratified by NTSB
phase × weather with a floor of 10 per cell, drawn by a hash so it is reproducible regardless of
Spark partitioning, and each row carries `sample_weight` so overall metrics estimate all accidents.
It is frozen once built. Narratives shared by several aircraft of one event are excluded, since
the model can't tell which aircraft to answer for (D-46, D-49).

### 5. Extraction: Claude reads only the narrative
For each sampled aircraft, Claude Haiku 5.5 receives a fixed system prompt (label definitions,
checked against the full findings data) and the narrative text, nothing else. A structured output
(JSON schema whose enums are imported from silver) forces the answer into the eval's vocabulary:
phase, weather, engine count, contributing factors (category, cause/factor, verbatim evidence
quote) and confidence (D-44, D-45). A test fails if the probable cause or any coded field could
reach the prompt. Results are appended to `silver.extractions` with model, prompt version and a
hash of the input, so re-runs skip answered rows, retry failures, and re-extract only narratives
the NTSB edits (D-48). The 1,500-row sample cost **$0.63** (D-47).

### 6. Eval: predictions vs. the NTSB's coding
`gold.eval_*` joins each prediction to its labels by `(ev_id, Aircraft_Key)`. Each field is scored
only where an answer key exists (an aircraft with no findings is left out, not counted as a miss),
a model "unknown" counts as wrong but is also reported as coverage, every rate is weighted and
reported with the raw row count behind it, and every metric is computed for all rows, without
leak-flagged rows, and by narrative source (D-49, D-50). 50 disagreements are kept for manual
review, since sometimes the NTSB's coding is the odd one out (D-16).

### 7. Gold: shaped for the app
`gold.accident_facts` has one row per aircraft (checked): the NTSB fields, the labels, the
probable-cause text for display, the model's answers where extracted, and a `report_url` to the
NTSB's report. The link format was verified in a browser; it exists only for accidents from
Oct 2016 on, whose ids carry the NTSB case number (10,344 aircraft). Older accidents have no
working direct link, so they are cited by NTSB number with the CAROL search page (D-51).
Gold and eval tables are exported as Parquet for the app (D-52).

### 8. The app: the model plans, pandas counts
A Streamlit app over the exported Parquet (pandas; no Spark or Databricks connection).
A question goes through four steps (D-52):
1. **Plan:** Claude turns it into filters chosen from the real label values (structured output).
2. **Compute:** pandas filters the accidents and ranks cause categories by aircraft count.
   Every number shown comes from here.
3. **Cite:** example accidents per top cause, those with a report link first.
4. **Answer:** Claude writes a short answer from the computed table and examples only, citing
   NTSB numbers as links.

About $0.001 per question. An Eval tab shows the metrics, the phase confusion matrix, per-category
precision and recall, and the disagreements.

## Results (Claude Haiku 5.5, prompt v1, 1,500 sampled aircraft)

Weighted to estimate all eligible accidents; "rows" is the number of sampled aircraft each figure
rests on (D-50).

| Field | Result | Rows | Reading |
|---|---|---|---|
| Phase of flight | accuracy **73.2%** (77.1% when answered), macro F1 0.58 | 1,393 | errors are mostly adjacent phases |
| Weather (VMC/IMC) | accuracy **44.9%**, but **98.3% when it answers** | 1,187 | most narratives don't state the conditions |
| Engine count | accuracy **85.5%** (98.7% when answered) | 1,272 | misses are "not stated" |
| Cause categories | precision 0.57, recall **0.73**, F1 0.64 | 1,166 | the model lists more categories than the NTSB codes |
| Cause vs. factor (2008-2020) | causes F1 0.57, factors F1 0.13 | 851 | the NTSB codes most findings as causes; the model often says "factor" |
| Evidence quotes | 92.4% found word for word in the narrative | 4,504 quotes | |

Largest phase confusions: takeoff → initial climb (38), maneuvering → enroute (29), landing →
approach (23); boundaries a prompt revision can tighten. Weather is largely limited by the text:
the NTSB's label comes from the weather report, which the narrative often doesn't restate.
Leak-flagged rows change no metric by more than 0.005 at this sample size (16 flagged rows).

## Running it

Requires Python 3.10+ and Java 17 (local Spark). On macOS: `brew install openjdk@17`, then set
`JAVA_HOME` to `/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home`.

```bash
pip install -e ".[dev,app]"
pytest                      # ~220 tests on small fixtures of real NTSB rows; no API calls
```

Development and tests run locally against fixtures (`tests/fixtures/`); the full data runs on
Databricks (Free Edition, serverless) (D-29):

```bash
databricks bundle deploy -t dev
databricks bundle run ntsb_pipeline -t dev                    # bronze → silver → gold → export
databricks bundle run ntsb_extraction -t dev --params limit=20  # paid trial run
databricks bundle run ntsb_extraction -t dev                  # every pending sampled row, then eval
```

Extraction reads the Anthropic API key from a Databricks secret scope:
`databricks secrets create-scope ntsb` and `databricks secrets put-secret ntsb anthropic_api_key`.

The app reads the exported Parquet and calls Claude from your machine:

```bash
databricks fs cp -r dbfs:/Volumes/ntsb/gold/exports ./data/app --overwrite
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env     # gitignored
streamlit run app/streamlit_app.py
```

Data files, Spark output and secrets are never committed.

## Repository layout

```
src/ntsb/bronze/      raw landing, Access reader, bronze writer, raw → bronze job
src/ntsb/silver/      cleaning and checks, narratives, events/aircraft, findings, phase, silver job
src/ntsb/llm/         output schema, prompt v1, input guard, Claude provider, sample, extraction job
src/ntsb/eval/        eval rows, metrics, eval job
src/ntsb/gold/        accident facts, cause stats, gold job, Parquet export
src/ntsb/qa/          planner, pandas queries, answer writer
app/streamlit_app.py  the app
databricks.yml        Asset Bundle: both jobs
docs/                 PLAN.md (what and in which order), DECISIONS.md (why, with numbers)
tests/                pytest, local Spark, fixtures of real rows
```

## Limitations and next steps

- **Extraction covers the 1,500-row sample.** The full ~28k narratives would cost about $7-8 on
  Haiku via the Message Batches API; a local model through Ollama is the planned free alternative.
- **Prompt v2:** tighter phase-boundary definitions, the NTSB's cause vs. factor convention,
  inferring IMC from reported visibility and ceilings, and when to answer "undetermined".
- **Report links** exist only for accidents from Oct 2016 on; a 20-link spot-check is still open.
- **Pre-2008 accidents** use a different findings coding system and are out of scope.
