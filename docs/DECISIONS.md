# Decisions

Every project decision so far, with the reason behind it. Add new entries at the bottom; if a
decision is reversed, mark the old entry **Superseded by D-NN** rather than deleting it.

## Scope and data

**D-01. Data source: the NTSB bulk database (`avall.mdb`).**
The NTSB's monthly-refreshed Access database has every table we need (events, aircraft,
narratives, coded findings, event sequence, code dictionaries) in one download.
`data.ntsb.gov` was added to the cloud dev environment's network allowlist to reach it.

**D-02. v1 covers accidents from 2008 onward.**
Post-2008 reports use one consistent findings coding system. Pre-2008 data uses a different
cause/factor system; adding it later means building a crosswalk into the same categories.

## Architecture

**D-03. Medallion architecture: bronze → silver → gold.**
Bronze is raw and unchanged (re-processable), silver is cleaned and joined, gold is ready to
query. It's the standard Databricks pattern and keeps every layer reproducible from the one below.

**D-04. Spark with Python for ETL; Parquet/Delta for storage.**
Matches the Databricks target. Delta is Parquet plus a transaction log, so files stay Parquet.

**D-05. Run Spark locally first, deploy to Databricks later.**
No Databricks workspace yet. Local PySpark + Delta mirrors Unity Catalog `catalog.schema.table`
naming, and `conf/{local,databricks}.yaml` makes the move a config change plus a Databricks
Asset Bundle (`databricks.yml`).

**D-06. Bronze: export each Access table with `mdb-export`, write to Parquet/Delta unchanged.**
**Superseded by D-28** (the reader changes; the rest of this entry still holds).
Adds only `_ingest_ts` and `_source_file`. Re-runs are idempotent per monthly file.

## Silver: joins and code normalization

**D-07. Join grain is `(ev_id, Aircraft_Key)`; event-level fields join on `ev_id` only.**
One event can involve several aircraft (e.g. a midair collision). Joining aircraft-level tables
on `ev_id` alone cross-attaches one aircraft's findings and engine count to the other,
double-counting causes and mislabeling single- vs multi-engine.

**D-08. "Normalize the codes" means five steps:**
1. Decode numeric hierarchical finding codes to readable text via the NTSB code dictionary.
2. Roll up hundreds of leaf codes into a dozen or so categories (e.g. `pilot_skill`,
   `aircraft_powerplant`, `weather`, `maintenance`), because leaf codes are too sparse to count.
3. Keep the cause (`C`) vs contributing-factor (`F`) flag separate.
4. Map NTSB phase-of-flight and weather codes onto the exact label set the LLM chooses from, so
   both sides of the eval share one vocabulary.
5. (Later, with pre-2008 data) crosswalk the old coding system into the same categories.

## LLM extraction

**D-09. Extraction is a Spark job between silver and gold, not a separate system.**
Each narrative goes to the model with a fixed prompt and a required JSON schema: phase of flight,
weather, engine count, contributing factors (each with an evidence quote), and confidence.
Results land in `silver.extractions` with `model`, `prompt_version` and `input_hash`, so
unchanged narratives are skipped on re-runs and prompt versions can be compared.

**D-10. Extract from the factual narrative (`narr_accp`) only.**
**Updated by D-38** (`narr_accf` fills in only when `narr_accp` is empty; the rest still holds).
The probable-cause text (`narr_cause`) and all NTSB coded fields are off limits for extraction and
eval: they're written from the same findings we score against, so reading them is reading the
answer key. Enforced by a fixed input-column list plus a unit test that fails if `narr_cause` or
a coded field reaches the prompt.

**D-11. Flag leakage inside the factual narrative too.**
Silver sets `leak_flag` on `narr_accp` rows containing probable-cause or findings language
("probable cause", "the NTSB determines", ...). The eval reports metrics with and without them.

**D-12. Tune on a stratified sample (~1–2k accidents) before the full run.**
Cheap iteration on the prompt. The bulk run can use the Message Batches API (cheaper, async).

**D-13. Model providers: Anthropic (default) and Ollama (local), switchable.**
One `LLMProvider` interface (`complete_json(prompt, schema)`); select with
`NTSB_LLM_PROVIDER=anthropic|ollama`. Anthropic gives the best quality. Ollama allows offline use,
and the eval can compare the two. API keys come from env/secrets and are never committed.

## Eval

**D-14. Phase of flight: accuracy, per-class precision/recall, and a confusion matrix.**
Rows are NTSB phase, columns are model phase. Off-diagonal cells show which phases get confused
(e.g. approach vs landing), which tells us whether to fix the prompt or merge classes.

**D-15. Causes are multi-label: per-category precision/recall/F1, causes and factors scored separately.**
Precision: when the model names a cause, how often it's right. Recall: of the accidents where the
NTSB names it, how many the model caught.

**D-16. Review a sample of 50 disagreements by hand.**
Sometimes the NTSB coding, not the model, is the odd one out.

**D-17. Eval visuals live in the Streamlit app's "Eval" tab.**
A confusion-matrix heatmap and a per-category precision/recall bar chart.

## Gold and Q&A

**D-18. Every cited report links to its NTSB report page (`report_url`).**
Built from the NTSB number. The exact CAROL URL format gets verified against real data before use.

**D-19. Q&A is a source-controlled Streamlit app (`app/`), separate from the Spark jobs.**
The model turns the question into validated filters and writes the final answer. The counts
always come from the data, never from the model.

**D-20. The app reads gold Parquet with pandas, not Spark or DuckDB.**
Gold tables are small and pre-aggregated, so pandas is enough and starts instantly with no JVM.
DuckDB was considered and dropped as an unnecessary extra tool.

**D-21. No vector search in v1; FAISS similarity search is phase 2.**
For coded questions ("single-engine, landing"), the structured filters already select the right
reports to cite. Embeddings + FAISS come later for free-text questions the codes don't capture
("distracted by a passenger").

**D-22. Offline mode is supported.**
With gold Parquet built and the Ollama model downloaded, the app runs without internet. Ingest,
the Anthropic provider, and opening report links still need a connection.

## Process

**D-23. Atomic commits, each reviewed before it's made.**
One logical change per commit, with its tests, leaving the repo working. Before every commit:
stage only that change, show `git diff --staged` plus the message, and wait for explicit approval.
Approving one commit doesn't approve the next.

**D-24. Data and generated files are never committed.**
`.mdb`, `.zip`, Parquet, Spark output, indexes and secrets are gitignored.

**D-25. GitHub repo `maanasjkompalli/ntsb-analyzer`, private for now; default branch `main`.**

**D-26. Development continues locally in VS Code with the Claude Code extension.**
`CLAUDE.md` carries the working rules; `docs/PLAN.md` and this file carry the context.

## Databricks

**D-27. Target Databricks Free Edition (serverless only); probe confirmed it can run the pipeline.**
A probe notebook run on Free Edition serverless (2026-11-19) found: `data.ntsb.gov` and the
`avall.zip` download (~97 MB) are reachable; `api.anthropic.com` is reachable, so extraction can
call Claude from Spark; PyPI works, so `%pip install` works. There is no root (`sudo` needs a
password), so system packages like `mdbtools` can't be installed. Serverless also means Spark
Connect APIs only: DataFrame code, no RDDs, `sparkContext`, or Maven/JAR libraries in notebooks,
and Delta is built in (`configure_spark_with_delta_pip` is local-only). Ollama stays local-only.

**D-28. Read the Access database with `access-parser` (pure Python) in every environment.**
`mdbtools` can't be installed on Databricks serverless (D-27), and exporting every table to CSV
first costs extra local disk. `access-parser` installs with pip and imports on serverless, so
local and Databricks share one bronze code path with no system dependency. It is a small, young
library (0.0.x), so the bronze step first verifies it against the real `avall.mdb`: every table
we need reads, and row counts and a spot check of values look right.

**D-29. Develop and test locally against small fixtures; full-data runs happen on Databricks.**
Local disk is too tight for the full `avall.mdb`, and fixtures keep tests fast and deterministic.
Fixtures are a handful of rows per table, kept as small text files (CSV/JSON) under
`tests/fixtures/`, chosen to cover the edge cases (e.g. a multi-aircraft event, a narrative with
leakage language, a pre-2008 event to filter out). NTSB data is public, so real rows may be used.
These are the one exception to D-24. The `access-parser` check from D-28 and every full
bronze → gold run happen on Databricks.

**D-30. `access-parser` passed verification on the real `avall.mdb`; keep it (closes D-28's check).**
Run on Free Edition serverless, 2026-11-19, `access-parser==0.0.6`, `avall.mdb` 564 MB:
all 20 tables read with no errors or ragged columns in about 3 minutes. `events` has 31,453 rows
with unique `ev_id` and dates 2008-01-01 to 2026-10-28. `aircraft`, `narratives` and `Findings`
are unique on `(ev_id, Aircraft_Key)` with no orphans, and 548 events have more than one aircraft.
Memo fields are intact: the longest `narr_accp` (79,256 chars) is complete, there are no
replacement characters, and long narratives that end without a period end in curly quotes,
figure captions or placeholder text in the source. Pin the version, since it's a 0.0.x library.
Source-data facts for silver to handle:
- `narr_accp` is empty for 4,211 narrative rows (about 40% of 2020+ accidents, rare before
  2018), and 3,232 events have no narrative row at all. Extraction covers only accidents with a
  factual narrative, and the eval reports that coverage.
- `Findings.Cause_Factor` is `C` or `F` for 43,520 rows, blank for 8,314 and null for 21,537.
- `Occurrences` and `seq_of_events` are empty; phase of flight comes from
  `Events_Sequence.phase_no`.
- Some narratives contain stub "place holder" sections.

**D-31. Land each raw `avall.zip` in a Unity Catalog Volume before bronze reads it.**
The NTSB publishes bulk data only as the monthly Access file; there is no database to connect
to, so `access-parser` is just the file reader, and the data store is Delta in Unity Catalog.
Bronze first copies the download to `/Volumes/ntsb/bronze/raw/` under a dated name (e.g.
`avall_2026-11.zip`), then reads from there. Every bronze table can then be rebuilt from the
exact file it came from, `_source_file` points to a file that still exists, and re-runs skip a
file that is already landed and ingested. Locally, the landing directory is under `./data/`.

**D-32. Set up the Databricks Asset Bundle right after `write_bronze`, not at the end.**
Supersedes the "later" timing in D-05. A minimal `databricks.yml` with one serverless job and a
bronze task goes in as soon as bronze can write; each later layer adds one task to the same job
(`bronze → silver → extract → gold → eval`). Bronze then runs end to end on the full data as a
real job from the start, and Databricks-only problems (Spark Connect limits, packaging, secrets)
show up one layer at a time. The package ships as a wheel built by the bundle; the Anthropic key
comes from a Databricks secret scope. Deploy with `databricks bundle deploy -t dev`, run with
`databricks bundle run`.

**D-33. Bronze write: explicit schema from the values, Delta-safe names, full overwrite per snapshot.**
A full-data survey (2026-11-20) found every `avall.mdb` column holds a single Python type, and
only four occur: `str`, `int`, `float`, `bool`. Dates arrive as text and stay text in bronze;
silver parses them. So bronze builds the schema from the values (`str`→string, `int`→long,
`float`→double, `bool`→boolean; `int`+`float`→double; any other mix fails) instead of letting
Spark infer it, because inference fails on the 27 all-null columns and on empty tables; those
become string. Four data-dictionary columns contain spaces, which Delta rejects; they become
underscores and keep their Access name in column metadata (`source_name`), rather than turning
on Delta column mapping for every reader of those tables. Each run overwrites the table and its
schema: `avall.zip` is a full snapshot, not a set of changes, so overwriting is idempotent, and
history lives in the landed zips (D-31) and Delta's version history.

**D-34. Pin `pandas<3`, `numpy<2`, `pyarrow<20` while on PySpark 3.5.**
`pyspark.testing.assertDataFrameEqual` imports pandas-on-Spark, which in PySpark 3.5.3 fails on
pandas 3 and NumPy 2; pyarrow 20+ requires NumPy 2. Databricks serverless runs pandas 2 and
NumPy 1.x, so the pins also keep local closer to it. Revisit if we move to Spark 4.

**D-35. Landing details: download-date names, SHA-256 dedupe, verified copy.**
Refines D-31. The NTSB sends no `Last-Modified` header, so a landed file is named by its UTC
download date, `avall_YYYY-MM-DD.zip` (a second, different file on the same day gets a
`_HHMMSS` suffix; names still sort chronologically). A download is landed only if its SHA-256
differs from the latest landed file; otherwise the run reports "nothing new" and bronze can be
skipped. Downloads go to a temp dir first and must be a zip containing `avall.mdb`, so a failed
or bogus download never reaches the Volume; the landed copy is re-hashed to catch a partial
copy. Verified on Databricks 2026-11-20: first run landed `avall_2026-11-20.zip` (97 MB) in
`/Volumes/ntsb/bronze/raw`, an immediate re-run kept nothing. On Free Edition the `ntsb`
catalog can't be created through the REST API (no metastore storage root), but
`CREATE CATALOG` from a serverless job works, using Default Storage.

**D-36. Raw → bronze: lowercase table names, an ingest log, skip only what the log records.**
`raw_to_bronze` extracts `avall.mdb` from the landed zip to a temp dir and writes every table
with one shared `_ingest_ts`. Bronze table names are lowercased (`Events_Sequence` →
`events_sequence`) because Unity Catalog lowercases names anyway, so local paths and Databricks
tables match. After all tables are written, one row (source file, SHA-256, ingest time, row
counts per table) is appended to `bronze._ingest_log`. `run` (land → raw_to_bronze) skips a
landed file only if the log records it; checking a single table instead could mistake a run that
failed partway for a finished one. `--force` re-ingests. Steps are named by the data they move:
`land_raw` (source → raw), `raw_to_bronze` (raw → bronze). Verified on Databricks 2026-11-20:
all 20 tables written in about 4.5 minutes with row counts matching D-30, and a re-run skipped
in 5 seconds.

**D-37. Bundle: one serverless job, wheel deps limited to what Databricks lacks.**
`databricks.yml` defines one job, `ntsb_pipeline`, whose tasks run on serverless in a shared
environment (`environment_version: "2"`) that installs the project wheel the bundle builds on
each deploy. The bronze task is a `python_wheel_task` calling the `ntsb-raw-to-bronze` console
script with `--conf ${workspace.file_path}/conf/databricks.yaml` (the bundle syncs repo files to
the workspace). The wheel's own dependencies are only `pyyaml`, `requests` and `access-parser`:
serverless already provides Spark, Delta, pandas, NumPy and pyarrow, and installing our pins
there would replace its versions. Local Spark and the D-34 pins live in a `local` extra, which
`dev` includes. The `dev` target uses development mode (job named `[dev <user>] ntsb-pipeline`,
schedules paused). Verified 2026-11-20: deploy built and uploaded the wheel, and a job run
completed (skipping bronze, since the file was already logged).

**D-38. Factual text is `narr_accp`, or `narr_accf` only when `narr_accp` is empty.**
Updates D-10 and D-11. A survey of bronze `narratives` (2026-11-22) found `narr_accp` empty for
4,211 rows; `narr_accf` has text in 4,205 of them, so the fallback recovers all but 6. In those
rows `narr_accf` is a short factual summary (median 748 characters), and judgment phrases
("probable cause", "failure to", "contributing to the accident", "the pilot's
inadequate/improper/failure") appear in 0.3% of them, less than in `narr_accp` itself. Spot-check:
14 rows read in full (12 random, seed 38, plus 2 earlier) were all factual accounts with no
probable-cause statement; some include the pilot's own admission ("he failed to extend the
landing gear"), the same kind of text `narr_accp` contains. When `narr_accp` has text,
`narr_accf` is the NTSB's analysis section, which is close to the answer key, so it is never
used then. `silver.narratives` carries `narr_factual` and `narr_source` (`accp` | `accf` | null),
and `leak_flag` (D-11) applies to `narr_factual`. Enforced in code: `silver_narratives` checks
every row before returning (`check_factual_source` raises if a row uses `narr_accf` while
`narr_accp` has text), and a test runs that check on the fixtures. "Has text" means at least one
non-whitespace character (`rlike '\S'`); Spark's `trim` strips only spaces, so a newline-only
`narr_accp` would otherwise count as text. The eval reports metrics by `narr_source`.

**D-39. Silver events and aircraft: same columns as bronze, cleaned, typed, checked; fail on surprises.**
`silver.events` (one row per `ev_id`, `ev_year >= source.min_year`) and `silver.aircraft` (one row
per `(ev_id, Aircraft_Key)`, only for events in `silver.events`) keep every bronze column; codes
are decoded in later steps. Every text column is trimmed of all whitespace (`\s`, not `trim`,
per D-38) and blanks become null, e.g. `wx_cond_basic` is blank in 5,397 events and airport ids
like `"O69 "` are padded. A survey of the full bronze tables (2026-11-22) found the date text
uniform: `ev_date` is `yyyy-MM-dd 00:00:00` in all 31,453 events (2008-01-01 to 2026-10-28,
matching `ev_year`), as is `aircraft.date_last_insp` where present (20,955 of 32,010);
`lchg_date` is a full timestamp; `ntsb_notf_date` is always null. So `ev_date`,
`ntsb_notf_date` and `date_last_insp` become dates and `lchg_date` a timestamp. Timestamps are
`TimestampNTZ`: Access stores wall-clock times with no zone, and a plain `TimestampType` would
attach the session zone and show shifted times to readers elsewhere (a local test read 18:05:31
back as 14:05:31 in EDT). `ev_time` and similar HHMM numbers stay as longs. Checks raise instead
of fixing data: an unparseable date, a null key or a duplicate key stops the job, since a new
snapshot that breaks these means the source changed and should not reach gold silently. Today
`ev_year >= 2008` keeps every event, since `avall.mdb` starts in 2008.

**D-40. `leak_flag`: named regex patterns on `narr_factual`, recall over precision.**
Implements D-11. `silver.narratives` gets `leak_phrases` (names of the patterns that match
`narr_factual`) and `leak_flag` (any match). The plan's example "the NTSB determines" never occurs
in the data, so the patterns were chosen by counting candidates on the full bronze table
(2026-11-23) and reading matches. Rows matching, by pattern (accp / accf):
`probable_cause` 84 / 1, `ntsb_determined` 45 / 1, `cause_of_accident` 61 / 6,
`caused_accident` 20 / 1, `contributed_to_accident` 175 / 36, `consistent_with_failure` 2 / 0.
About 340 of 28,665 narratives (1.2%) match any pattern; the silver run on Databricks recounts.
What the matches are: "NTSB determined the probable cause" is a real conclusion, usually about an
earlier accident of the same aircraft but sometimes this one (20110216X44712 contains its own
probable-cause statement); "cause of the accident" is often the pilot's opinion;
"contributed to the accident" is mostly boilerplate ("no mechanical failures ... that contributed
to the accident"); "consistent with the pilot's failure to..." is NTSB analysis wording. Recall
is favored over precision: a missed leak inflates the eval, while a false flag only removes a row
from the flagged-excluded view. Keeping the pattern names lets the eval also run a strict view
(only `probable_cause` / `ntsb_determined`) without rerunning silver. Left out: "failure to"
(231 accp rows), "improper" (381), "inadequate" (153), "findings" (606), which in factual text
mostly describe facts ("improperly installed", "failure to comply with the bulletin", "autopsy
findings"), and "consistent with the pilot's decision", which matched a factual sentence. Only
`narr_factual` is scanned; `narr_accf`-as-analysis and `narr_cause` never are. The eval reports
metrics on all rows and on `leak_flag = false` rows; the gap between them measures how much
leakage helps the model.

**D-41. Findings: decode via the dictionary, 16-category rollup, role recorded only for 2008-2020.**
Implements D-08 steps 1-3 as `silver.findings_normalized`, one row per
`(ev_id, Aircraft_Key, finding_no)` (unique on the full data: 73,371 rows, no orphans).
Survey of the full bronze tables, 2026-11-23:
- **Code structure.** `finding_code` is 10 digits and always equals `category_no` ‖
  `subcategory_no` ‖ `section_no` ‖ `subsection_no` ‖ `modifier_no`. The data dictionary keys
  the first 8 digits (1,019 entries, text "A - B - C - D", always 4 parts) and the last 2
  (73 modifier entries, whose meaning depends on the category: 01-30 aircraft, 31-60 personnel
  "who", 61-80 organizational, 81-98 environmental, 00/99 any). Both lookups are unique.
- **Decode by code, not text.** `finding_description` has 7,936 variants for 4,247 codes (up to
  10 per code: truncated, reworded, " - C" appended), so it is used only as a fallback: 11
  findings use `01011100` ("Placards and markings", missing from the dictionary) and 151 use
  modifiers 27 and 98 (missing too). Fallback rows have `decode_source = 'description'`; level
  text comes from the description only when it splits into exactly 5 parts. New codes take the
  same path instead of failing the monthly job.
- **Rollup.** 4,247 codes, median 2 findings each, 1,680 seen once: too sparse to count. The 16
  rollup categories (`ROLLUP_RULES` in `silver/findings.py`) come from the 21 subcategories,
  with two finer splits: `fuel_fluids` (01-07-10) and `maintenance` (01-01, 02-06-20, and any
  personnel finding whose modifier is 41 "Maintenance personnel"). Rules are checked in order,
  first match wins. Approximate sizes: aircraft_control_performance 14.6k,
  personnel_task_performance 14.1k, personnel_decision 8.3k, weather 7.3k,
  terrain_obstacles_surface 6.5k, aircraft_systems 4.7k, aircraft_powerplant 4.1k,
  personnel_attention_perception 3.1k, undetermined 2.2k, fuel_fluids 2.2k, maintenance 1.9k,
  personnel_experience_knowledge 1.3k, personnel_physical 0.8k, aircraft_structure 0.8k,
  organizational 0.8k, other 0.6k. These are the labels the extraction model chooses from
  (D-08 step 4). A loss of control is usually coded as two findings, the what
  (`aircraft_control_performance`) and the who (`personnel_task_performance`); they stay separate.
- **Role (C/F).** `Cause_Factor` is C (37,763) or F (5,757) only for 2008-2020; it is a single
  space for 8,314 findings and null for 4,543 in 2008-2020, and null for all 16,994 findings
  from 2021 on. The description's " - C"/" - F" suffix agrees with the column everywhere both
  exist and is absent from 2021 on, so nothing is recoverable. `role` is `cause`, `factor` or
  null as recorded (named `role` because Spark column names are case-insensitive and
  `cause_factor` would collide with `Cause_Factor`). The eval scores category match on all
  findings, all years, and causes vs factors only on 2008-2020, reporting that coverage. Ranking
  by causes only in the Q&A would drop every accident from 2021 on; decided at gold.

**D-42. Phase and weather labels: the NTSB side of the eval, in the model's vocabulary.**
Implements D-08 step 4. These are labels (the answer key the model is graded against), not model
inputs: they are never shown to the extraction model (D-10).
- **Phase** (`silver.flight_phase`, one row per silver aircraft, D-07 grain): the phase of the
  aircraft's defining event (`Events_Sequence.Defining_ev`). Full data, 2026-11-23: 31,119
  aircraft have exactly one defining event, 179 have none (151 of them a single occurrence,
  which is used, `phase_source = 'only_occurrence'`; 28 several, left null), and 712 have no
  sequence at all (null; not guessed). `phase_no` (text, 3 digits) is labeled by range into 12
  labels (`PHASE_RANGES` in `silver/phase.py`): the NTSB main phases at multiples of 50, with
  prior-to-flight, standing and pushback merged into `standing`, after-landing into `taxi`,
  autorotation (601) into `emergency_descent`, post-impact and other into `other`, and 990 as
  `unknown`. A `phase_no` outside the ranges fails the job: it is a closed set of about 50 codes.
  Phase text comes only from the dictionary's `Events_Sequence` entries ("NNNxxx"); the
  dictionary's 3-digit phase entries are an older system with overlapping numbers (550 there is
  "Descent", here "Landing"). 553 and 601 are missing from the dictionary (605 and 590
  occurrences) and come from a two-entry addendum.
- **Weather** (`silver.events.weather`): `wx_cond_basic` VMC → `vmc` (24,494), IMC → `imc`
  (1,242), Unk → `unknown` (320), null → null (5,397). `unknown` and null are different: the
  investigator recorded "unknown" versus nothing was recorded, and nulls grow from 98 events in
  2008 to about 460 a year now. Any other value fails the job. The eval scores weather only where
  the NTSB label is `vmc` or `imc`, and phase only where it is not null or `unknown`; it reports
  how many rows each rule leaves out.

**D-43. Silver task: rebuild every silver table from bronze each run, reconcile counts first.**
`ntsb-bronze-to-silver` (`silver/bronze_to_silver.py`) is the job's second task, after bronze.
It reads the six bronze inputs, builds `silver.events`, `aircraft`, `narratives`,
`findings_normalized` and `flight_phase`, and overwrites them whole: bronze is a full snapshot
and the tables are small, so a rebuild is simpler than tracking changes and always consistent.
It runs even when bronze skips an already-ingested file (cheap, idempotent). On Databricks it
creates `ntsb.silver` if missing (`CREATE SCHEMA IF NOT EXISTS`). Before anything is written,
each table is reconciled with bronze: its row count must equal the bronze rows whose `ev_id` is
in `silver.events`, a path independent of the joins that built it, so a join that drops rows
(orphans, key mismatches) or duplicates them (fan-out) fails the run. Each run prints the
counts below, read back from the written tables.
First full run, 2026-11-23, serverless, about 3 minutes (bronze skipped):
- Reconciled: events 31,453, aircraft 32,010, narratives 28,671, findings 73,371, flight phase
  32,010; nothing dropped by `min_year` 2008.
- Confirms D-38 with the strict `\S` check: `narr_source` accp 24,460, accf 4,205, none 6
  (4,211 without `narr_accp` text); accf median 748 characters. The spot-check notebook passed
  the D-38 rule on every row and wrote its 30-row sample (seed 42); a scan found no
  probable-cause language in it.
- Confirms D-40: 339 narratives flagged (1.2%); per pattern probable_cause 85, ntsb_determined
  46, cause_of_accident 67, caused_accident 21, contributed_to_accident 211,
  consistent_with_failure 2.
- Confirms D-41: 159 findings decoded from the description (11 + 151, less 3 placard findings
  that also have modifier 27); role cause 37,763, factor 5,757, null 29,851; rollup counts as
  listed there.
- D-42: phase from the defining event for 31,119 aircraft and the only occurrence for 151; null
  for 740 (28 + 712). Labels: landing 8,973, enroute 5,765, maneuvering 3,751, takeoff 3,597,
  approach 3,389, initial_climb 2,925, taxi 975, unknown 847, standing 642, emergency_descent
  271, other 100, uncontrolled_descent 35 (the counts in `PHASE_RANGES` comments are defining
  events only). Weather vmc 24,494, imc 1,242, unknown 320, null 5,397.
Locally, Spark logs "Code grows beyond 64 KB" on the widest tables: whole-stage code generation
falls back to interpreted execution for that stage. It is a performance fallback, not an error,
and results are unaffected.

**D-44. Extraction contract: schema in the silver vocabulary, prompt v1, a fixed input, Opus 5.5.**
Implements D-09 and D-10's guard; updates D-13. Each narrative's answer is a JSON object
(`llm/schema.py`): `phase_of_flight`, `weather_condition`, `engine_count`,
`contributing_factors` (a list of `{category, role, evidence}`) and `confidence`. Its enums are
imported from silver (`PHASES`, `WEATHER`, `ROLLUPS`), so predictions and labels share one
vocabulary by construction. The schema is sent as a structured output (`output_config.format`),
so every successful answer parses and uses only those values; the remaining failures (a refusal,
output cut off at `max_tokens`) are recorded per row from the API's `stop_reason`. `evidence` is a
verbatim quote per factor (checkable against the narrative, read in the D-16 review) and
`confidence` lets the eval check calibration. Prompt v1 (`llm/prompts/v1.py`) defines every label
in general terms, written from the code hierarchy each label rolls up; it describes the
vocabulary, never an accident. The category definitions were checked against the most common
sections and subsections of each rollup in the full findings data (2026-12-01, before any
extraction ran) and corrected where the first draft was wrong: light conditions (dark night 467,
glare 118) and carburetor-icing conditions (456) are `weather`, not `other`; fuel planning (732)
and preflight inspection (568) are `personnel_task_performance`; `personnel_decision` covers
actions done incorrectly, late, not at all or forgotten (about 4,000 findings), not only
decisions; trees, wires and birds are `terrain_obstacles_surface`; aircraft design and
manufacture are `organizational`. It asks for the phase of the defining event (D-42), not where the
aircraft came to rest, and notes that a loss of control usually spans
`aircraft_control_performance` and `personnel_task_performance`, the NTSB's own convention
(D-41). The system prompt is identical across requests, so it can be cached. The input guard
(`llm/inputs.py`): extraction starts from `extraction_input`, which keeps only `ev_id`,
`Aircraft_Key` and `narr_factual`, and `user_message` takes the narrative text alone; tests
check the column list and that no fixture prompt contains its probable cause. Run choices
(2026-12-01): `claude-opus-5-5` for the sample; the job runs on Databricks with the API key in a
secret scope (D-27: `api.anthropic.com` is reachable); synchronous calls for the sample, the
Message Batches API for the full run; a 1,500-row sample stratified by NTSB phase x weather
(D-12). The Ollama provider is deferred: Anthropic only for now (updates D-13).

**D-45. Claude provider: one request per narrative, failures recorded per row, fallback model recorded.**
`ClaudeExtractor` (`llm/providers/anthropic.py`) sends `claude-opus-5-5` the cached system prompt,
the narrative as the only user content, and the answer schema as a structured output, at effort
`medium` (Opus 5.5's default, set explicitly) with `max_tokens` 16,000 (room to think; the answer
is a few hundred tokens). The SDK retries 408/409/429/5xx and connection errors up to 5 times with
backoff. What happens after that is split by cause: per-row failures (a refusal, `max_tokens`
reached, a rate limit or server error that outlasted the retries, a dropped connection) are
returned as an `Extraction` with `error` set and stored, so a re-run retries only those rows; setup
failures (bad key, missing permission, unknown model, malformed request) raise and stop the run,
since every row would fail the same way. Server-side refusal fallbacks are on
(`fallbacks="default"`, beta `server-side-fallback-2026-07-01`): a declined request is re-run on a
fallback model in the same call rather than lost. Because that answer comes from another model,
every result records `served_model`, and the eval reports Opus-only metrics alongside. Usage
(input, cache-read and output tokens) and the request id are kept per row for cost tracking and
support. `anthropic` moves from the `llm` extra into the wheel's dependencies: serverless doesn't
ship it.

**D-46. Extraction sample: 1,500 aircraft, phase x weather strata with a floor, frozen.**
Implements D-12 (`llm/sample.py`, `silver.extraction_sample`). Eligible: aircraft with factual
text, except where one narrative is shared by several aircraft of the same event (353 events, 711
rows): the model can't tell which aircraft to answer for, while phase and engine count are labeled
per aircraft; the 90 events where each aircraft has its own narrative stay in. That leaves 27,952
eligible aircraft in 50 non-empty NTSB phase x weather cells (null labels form a `none` cell),
from 7,916 (`landing x vmc`) down to 1. Each cell gets `min(10, size)` rows (454 in all), and the
rest is shared in proportion to size by the largest-remainder method, so the total is exactly
1,500. Within a cell, rows are taken in order of `xxhash64(seed, keys)`, which picks the same rows
however Spark partitions the data (`rand(seed)` does not). Each row carries `sample_weight` = cell
rows / rows drawn; per-class metrics need no weights, overall figures are weighted averages. The
table holds keys and strata only; the extraction job reads text through `extraction_input`. It is
built once and left alone on later runs unless forced (`--force`), so a monthly refresh never
replaces rows that already have extractions. Runs as the `sample` task of a separate
`ntsb-extraction` job, on demand rather than monthly, since extraction costs money per row.
First build, 2026-12-02 (about 1.5 minutes): 1,500 rows; by phase landing 357, enroute 224,
maneuvering 168, takeoff 160, approach 155, initial_climb 140, taxi 63, none 57, standing 54,
unknown 50, emergency_descent 31, other 22, uncontrolled_descent 19 (a random 1,500 would hold
about 2); by weather vmc 1,043, none 209, imc 144 (random: about 65), unknown 104. Checked in SQL:
weights sum to 27,952, no row from a shared-text event or outside the eligible set, keys unique.
Not stratified, so in natural proportion: `narr_source` accp 1,334 / accf 166; `leak_flag` true
on 16 rows only, so the with/without-flag gap says little at this size (339 flagged in the full
run); 1,184 rows from 2008-2020, where cause vs factor can be scored (D-41).

**D-47. Extract with Claude Haiku 5.5, within a ~$5/month API budget.**
Updates D-44 (model) and D-45 (fallbacks). The Anthropic API is billed per token, separately
from a claude.ai subscription, and the budget is about $5 a month. Estimated per 1,500-row
sample (about 1.5k cached system-prompt tokens, 600 narrative tokens and 1k output tokens per
row, thinking included): Opus 5.5 ~$35, Sonnet 5.5 ~$18, Haiku 5.5 ~$1 ($0.10 / $0.50 per million
input / output tokens). Haiku 5.5 runs the whole sample and leaves room for prompt iterations;
Opus would fit only about 150 rows, too few for per-class metrics. Haiku 5.5 has no server-side
refusal fallback, so the `fallbacks` parameter and its beta are dropped: a refusal is a per-row
error and every stored answer comes from one model (`served_model` is still recorded). Effort stays
`medium`, set explicitly; thinking is on by default. A 20-row trial runs before the sample to
measure the real cost per row. Long term, extraction may move to a local Ollama model only (free);
`extract(narrative) -> Extraction` stays the one interface a provider has to implement.

**D-48. Extraction job: pending rows only, appended with checkpoints, sent from a driver thread pool.**
`ntsb-extract` (`llm/extract.py`) is the `extract` task of the on-demand `ntsb-extraction` job,
after `sample`. It reads `extraction_input` for the sampled keys and gives each row
`input_hash = sha2(narr_factual, 256)`. Rows that already have a successful answer for the same
`(model, prompt_version, input_hash)` are skipped, so re-running a finished job calls nothing, a
failed row is retried, and a narrative the NTSB edits is extracted again. Pending rows (at most
`limit`, a job parameter defaulting to `all`) are collected to the driver and sent from 8
threads: the calls are network-bound, and 1,500 rows fit easily on the driver (the full run is
planned on the Message Batches API instead). Results, failures included, are appended to
`silver.extractions` every 100 rows, so a crash loses at most one chunk of paid work; a setup
failure writes what finished, then stops. Every attempt is kept; `latest_answers` gives the
newest success per row for one model and prompt version, which the eval reads. The API key comes
from the `ntsb` secret scope (`anthropic_api_key`), named in `conf/databricks.yaml`, through
`dbutils.secrets`; it is never printed or stored. Each run reports tokens and an estimated cost
from per-model prices. Spark Connect resolves a table lazily, at the first action, so the
first-run check for `silver.extractions` forces resolution (`.schema`) inside its `try`; locally
classic Spark fails at the read itself. First run, 2026-12-02, `limit=20` (the first 20 keys, all
early 2008, so a smoke test rather than a score): 20 answered, no errors, 17.8 s, $0.011 ($0.00055
per row, so about $0.83 for the sample). Per row: about 1,770 uncached input tokens (narratives run
longer than the 600 assumed in D-47), a 2.7k-token cached system prompt (written once by each of
the first 8 parallel calls, then read), about 450 output tokens.

**D-49. Eval: per-field scopes, weighted rates with raw support, slices, stable disagreement sample.**
Implements D-14 to D-16 (`eval/rows.py`, `eval/metrics.py`). `eval_rows` puts each sampled
aircraft's latest answer next to its NTSB labels by `(ev_id, Aircraft_Key)` (weather by `ev_id`),
with a scope per field: phase where the NTSB phase is known (not null or `unknown`), weather where
it is `vmc` or `imc`, engine count where `num_eng` is recorded, categories where the aircraft has at
least one finding, cause vs factor where a role was recorded (2008-2020). Outside a scope there is
no answer key, so the row is left out, not counted as a miss; inside it, a model `unknown` or null
counts as wrong for accuracy and shows up separately as lower coverage (`accuracy_when_answered`
isolates the two). In the sample: 334 of 1,500 aircraft have no findings, 228 no `num_eng`, 851 a
recorded role. Metrics: accuracy, coverage, per-class precision / recall / F1 and macro F1 for the
single-label fields; per-category precision / recall / F1 plus micro and macro averages for
categories, causes and factors (each in-scope aircraft is one yes/no decision per category); the
share of evidence quotes found verbatim in the narrative and category precision for verbatim vs
other quotes; the phase confusion matrix (NTSB rows x model columns). Every metric is computed for
the slices `all`, `no_leak_flag` (D-40), `accp` and `accf` (D-38). Corrects D-46: per-class rates
are not weight-free, since strata are phase x weather and rows of one class carry different
weights; every rate is therefore weighted by `sample_weight` (an estimate for all eligible
accidents) and reported with `support`, the raw row count behind it, plus an unweighted accuracy
for comparison. For the manual review (D-16), 50 in-scope disagreements (20 phase, 10 weather, 20
categories, no row twice) are chosen in a stable hash order. Metric math is pandas on the
driver: the eval rows are 1,500 small rows. The Python `F.instr` takes only a literal search
string, so the per-quote verbatim check is a SQL `transform` with `instr`.

**D-50. Eval job: gold.eval_* rebuilt each run; first results for Haiku 5.5 / prompt v1.**
`ntsb-eval` (`eval/run.py`) is the `eval` task of `ntsb-extraction`, after `extract`. It grades
the latest successful answers (`latest_answers`) for one model and prompt version and overwrites
`gold.eval_rows` (one row per graded aircraft), `gold.eval_metrics` (slice x field x class x
metric, value and support; undefined rates are null, not NaN), `gold.eval_confusion_phase` (rows
and weighted rows per NTSB x model phase) and `gold.eval_disagreements` (the D-16 review set, with
the narrative), each tagged with `model` and `prompt_version`. It makes no API calls, so it is
free to rerun; on Databricks it creates `ntsb.gold` if missing. `eval_rows` is written first and
read back, and the stored table feeds the metrics and the disagreements join: the lazy plan
behind it (7 joins plus array transforms) was otherwise recomputed for each use, and nesting it in
another join stalled the optimizer in the long-lived local test session. Sample run, 2026-12-02 (1,480
rows plus the 20-row trial: 1,500 answered, no errors, $0.63 in all, 9 minutes; 4,504 factors;
225 aircraft with none). Weighted results, slice `all`:
- Phase: accuracy 0.732 (unweighted 0.673), coverage 0.949, 0.771 when answered, macro F1 0.579.
  Largest confusions are adjacent phases: takeoff -> initial_climb 38, maneuvering -> enroute 29,
  landing -> approach 23, approach -> landing 15, initial_climb -> takeoff 14; `unknown` for 63.
- Weather: accuracy 0.449, coverage 0.456, 0.983 when answered. The model is right when it
  commits but most narratives do not state the conditions (the label comes from the weather
  report, not the text); on `accf` rows accuracy is 0.045.
- Engine count: accuracy 0.855, coverage 0.867, 0.987 when answered; `accf` 0.625.
- Categories: micro precision 0.571, recall 0.725, F1 0.639, macro F1 0.507: the model lists more
  categories than the NTSB codes. Best F1: aircraft_control_performance 0.79, weather 0.78,
  fuel_fluids 0.75, personnel_task_performance 0.72; worst: other 0.21, aircraft_structure 0.22,
  organizational 0.24, maintenance and personnel_experience_knowledge (precision about 0.25);
  undetermined precision 0.78, recall 0.25.
- Cause vs factor (2008-2020): causes micro F1 0.57; factors micro F1 0.13 (precision 0.07): the
  NTSB codes most findings as causes, while the model calls many issues factors.
- Evidence: 92.4% of quotes verbatim; category precision 0.60 for verbatim quotes, 0.56 otherwise.
- Slices: `no_leak_flag` within 0.005 of `all` everywhere (16 flagged rows); `accf` (166 rows)
  better on phase (0.824 vs 0.718) and categories, worse on weather and engine count, which the
  short summaries leave out.
Candidates for prompt v2: phase boundary definitions (takeoff vs initial climb, maneuvering vs
enroute, approach vs landing), the NTSB's cause vs factor convention, and when to use
`undetermined`; weather coverage is largely limited by the text.

**D-51. Gold: accident_facts per aircraft, cause_stats per group; report links only where verified.**
Implements D-18 and the gold half of the plan (`gold/facts.py`, `gold/silver_to_gold.py`), as the
`gold` task after `silver` in the monthly pipeline. `gold.accident_facts` has one row per silver
aircraft (checked before writing): NTSB number, date, place, injuries, light, aircraft make /
model / category / engines (and `engines` grouped 0, 1, 2, 3+, unknown), damage, FAR part, the
labels (phase, weather, cause categories as `categories` / `causes` / `factors`), the probable
cause text for display (`narr_cause`, never a model input, D-10), the latest answers for the
current model and prompt version where the aircraft was extracted (`pred_*`, null columns before
the first extraction), and `report_url`. `gold.cause_stats` counts aircraft, not findings, by
`basis` (`any`: every finding, all years; `cause` / `factor`: by recorded role, 2008-2020) x phase
x engines x aircraft category x weather x category, with fatal-aircraft counts; missing labels
group as `none`. Rankings come only from the NTSB labels; predictions are display-only.
Report links (2026-12-02): the CAROL report
`https://data.ntsb.gov/carol-repgen/api/Aviation/ReportMain/GenerateNewestReport/{case}/pdf`
opened in a browser for case 199500 shows ERA25LA088 (Naples, FL, 2025-01-01), the accident with
`ev_id` 20250102199500. The case number is the last 6 digits of all-digit `ev_id`s (Oct 2016 on,
10,127 events). Older `ev_id`s ("20080117X00068", 21,424 events, 2008 to Sept 2020) contain no
case number, and no other format resolved: the legacy `ntsb.gov/Pages/brief.aspx?ev_id=` page
returns "Page Not Found" with HTTP 200, and the docket search
(`data.ntsb.gov/Docket/?NTSBNumber=`) finds neither a 2008 nor a 2025 accident. Their
`report_url` is null; the app shows the NTSB number and the CAROL search page instead. Scripted
checks get HTTP 403 from CAROL, so links are verified in a browser; the 20-link spot-check runs
from the app. First run, 2026-12-02 (the pipeline also ingested that day's monthly file:
events 31,551, aircraft 32,111, every silver table reconciled): accident_facts 32,111 rows,
10,344 with a report link, 25,037 with findings, 1,500 with predictions; cause_stats 4,665 rows.
The refresh changed 1 of the 1,500 sampled narratives, which the next extraction run re-extracts
(its `input_hash` no longer matches).

**D-52. The app: the model plans and writes, pandas counts; gold exported as Parquet.**
Implements D-19 and D-20. `ntsb-export-gold` (`gold/export.py`) is the last task of both jobs: it
writes `accident_facts`, `cause_stats` and the `eval_*` tables as Parquet to the
`ntsb.gold.exports` Volume (created if missing; absent tables skipped), downloaded once with
`databricks fs cp -r dbfs:/Volumes/ntsb/gold/exports ./data/app` (2.6 MB on 2026-12-02; `data/` is
gitignored). `app/streamlit_app.py` loads them with pandas: no Spark, no Databricks connection.
Q&A (`qa/`) splits the work so the model never produces a number:
- `qa/planner.py`: Claude Haiku 5.5 (effort `low`) turns the question into a plan through a
  structured output whose enums are the real label values (phases, engine groups 0/1/2/3+,
  aircraft category codes, vmc/imc, the 16 cause categories, basis any/cause/factor), plus years,
  fatal-only, and an `unsupported` intent; only the question is sent.
- `qa/data.py`: pandas filters `accident_facts`, ranks cause categories by aircraft (not findings),
  with shares over the filtered aircraft that have findings on the chosen basis, and picks example
  accidents (linked first, then most recent). It ranks from `accident_facts` rather than
  `cause_stats` because year and fatal-only filters need row-level data; `cause_stats` stays in
  gold for other consumers but the app does not read it.
- `qa/answer.py`: Haiku writes a short answer from the question, the filters, the computed table
  and the examples (with their probable-cause text, allowed for display, D-10), told to use no
  other numbers and to cite with the given markdown links; accidents without a verified link
  (before Oct 2016, D-51) are cited by NTSB number with the CAROL search page.
About $0.001 per question (two Haiku calls). The key comes from `ANTHROPIC_API_KEY`, loaded from
a gitignored `.env`, since the Databricks secret scope is readable only inside Databricks. The
Eval tab shows the headline metrics per slice, the phase confusion matrix and per-category
precision / recall from `gold.eval_*`, and the 50 disagreements with their narratives. Charts
(Altair) follow the dataviz reference palette: the ranking is one series in one hue with share
labels; the confusion matrix is a single-hue sequential ramp (light to dark on light surfaces,
reversed on dark); precision vs recall uses categorical slots 1 and 2 in fixed order with a
legend, validated by the palette script in both modes (CVD Delta E 24.7 light, 26.8 dark; all
checks pass). Checked 2026-12-03: the app renders headless (Streamlit AppTest) with no exceptions
in either tab or any eval slice, and report PDFs opened from answers showed the matching
accidents (user check; the formal 20-link spot-check is still open).
