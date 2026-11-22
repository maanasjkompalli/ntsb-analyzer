# CLAUDE.md

NTSB accident report analyzer: Spark medallion pipeline (bronze → silver → gold) + LLM extraction
+ eval against NTSB coded causes + Streamlit Q&A with cited reports.

Read `docs/PLAN.md` (what we're building, build order) and `docs/DECISIONS.md` (why) before
starting work. Record any new decision as the next `D-NN` entry in `docs/DECISIONS.md`.

## Rules

- **Commits:** atomic, one logical change each, with its tests, leaving the repo working.
  Before every commit, stage only that change, show the user `git diff --staged` and the proposed
  message, and **wait for an explicit yes**. Approving one commit doesn't approve the next.
- **No answer leakage:** extraction prompts get the factual text only: `silver.narratives.narr_factual`,
  which is `narr_accp`, or `narr_accf` only when `narr_accp` is empty (D-38). When `narr_accp` has
  text, `narr_accf` is the NTSB analysis and is off limits. Never pass `narr_cause` (probable
  cause) or any NTSB coded field to the model during extraction or eval.
- **Join grain:** aircraft-level tables join on `(ev_id, Aircraft_Key)`; event-level on `ev_id`.
- **Numbers come from data:** in Q&A, counts and rankings are computed with pandas over gold
  tables; the model only plans the query and writes the answer with citations + `report_url` links.
- **Never commit** data files (`.mdb`, `.zip`, Parquet, Spark output, indexes) or secrets.
  Exception: small text fixtures (CSV/JSON, a handful of rows) under `tests/fixtures/`.
- **Local = fixtures, Databricks = full data.** Develop and test locally against fixtures; run the
  full `avall.mdb` pipeline on Databricks.

## Commands

```bash
source .venv/bin/activate   # sets JAVA_HOME to Java 17 for local Spark
pip install -e ".[dev]"     # install (includes the `local` Spark extra)
pytest                      # tests

databricks bundle validate                   # Databricks (profile: maanasjkompalli)
databricks bundle deploy -t dev              # builds the wheel, uploads wheel + repo files
databricks bundle run ntsb_pipeline -t dev   # runs the pipeline job on serverless
```

Requires Java 17 (Spark). The NTSB Access database is read with `access-parser` (pure Python,
no system install), so the same bronze code runs locally and on Databricks serverless.

Databricks target is Free Edition (serverless): use DataFrame/Spark Connect APIs only, no RDDs,
`sparkContext`, or JVM access. CLI profile: `maanasjkompalli`.
