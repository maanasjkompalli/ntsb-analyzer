"""NTSB accident Q&A and extraction eval (D-19, D-20, D-52).

    streamlit run app/streamlit_app.py

Reads the exported gold Parquet in data/app (see ntsb.gold.export) with pandas: no Spark, no
Databricks connection. Q&A uses two small Claude calls per question (plan, then write); every
number shown is computed by pandas from the NTSB's coding (ntsb.qa.data). The API key comes from
ANTHROPIC_API_KEY, loaded from .env when present.
"""

from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import anthropic
import pandas as pd
import streamlit as st

from ntsb.qa import data as qa
from ntsb.qa.answer import answer_prompt, describe, write_answer
from ntsb.qa.planner import plan

EXAMPLE = "What causes most accidents in single-engine planes during landing?"

# Chart colors (dataviz reference palette; categorical pair validated for colorblind separation and
# contrast in each mode). Sequential: one hue, light -> dark on light surfaces, reversed on dark.
PALETTE = {
    "light": {"series": ["#2a78d6", "#eb6834"], "sequential": ["#cde2fb", "#0d366b"], "ink": "#0b0b0b",
              "secondary": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7"},
    "dark": {"series": ["#3987e5", "#d95926"], "sequential": ["#0d366b", "#9ec5f4"], "ink": "#f0efec",
             "secondary": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835"},
}
METRIC_NAMES = {
    ("phase", "accuracy"): "Phase of flight: accuracy",
    ("phase", "coverage"): "Phase of flight: answered (not 'unknown')",
    ("weather", "accuracy"): "Weather (VMC/IMC): accuracy",
    ("weather", "accuracy_when_answered"): "Weather: accuracy when the model answered",
    ("weather", "coverage"): "Weather: answered (not 'unknown')",
    ("engines", "accuracy"): "Engine count: accuracy",
    ("categories", "micro_precision"): "Cause categories: precision",
    ("categories", "micro_recall"): "Cause categories: recall",
    ("categories", "micro_f1"): "Cause categories: F1",
    ("causes", "micro_f1"): "Causes only (2008-2020): F1",
    ("factors", "micro_f1"): "Contributing factors only (2008-2020): F1",
    ("evidence", "verbatim_share"): "Evidence quotes found word for word",
}
SLICE_NAMES = {"all": "All sampled accidents", "no_leak_flag": "Excluding narratives that state a cause",
               "accp": "Full factual narrative (accp)", "accf": "Short summary only (accf)"}


def load_env(path: Path = Path(".env")) -> None:
    """KEY=VALUE lines into the environment (an existing variable wins). Never printed."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def colors() -> dict:
    return PALETTE["dark" if st.context.theme.type == "dark" else "light"]


def styled(chart: alt.Chart, c: dict) -> alt.Chart:
    """Recessive chrome: muted axis labels, hairline grid, no frame, transparent background."""
    return (chart.configure(background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=c["secondary"], titleColor=c["secondary"], gridColor=c["grid"],
                            domainColor=c["axis"], tickColor=c["axis"], labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=c["secondary"], titleColor=c["secondary"], orient="top"))


@st.cache_data
def tables() -> dict[str, pd.DataFrame]:
    return qa.load()


def ranking_chart(ranked: pd.DataFrame, c: dict) -> alt.Chart:
    """Top cause categories by aircraft: one series, so one hue, no legend, share labels."""
    base = alt.Chart(ranked).encode(
        y=alt.Y("name:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        x=alt.X("aircraft:Q", title="Aircraft with this cause category"),
        tooltip=[alt.Tooltip("name:N", title="Category"), alt.Tooltip("aircraft:Q", title="Aircraft"),
                 alt.Tooltip("share:Q", title="Share of aircraft with findings", format=".0%")])
    bars = base.mark_bar(color=c["series"][0], cornerRadiusEnd=4, height={"band": 0.6})
    labels = base.mark_text(align="left", dx=6, color=c["secondary"]).encode(
        text=alt.Text("share:Q", format=".0%"))
    return styled((bars + labels).properties(height=40 * len(ranked) + 20), c)


def confusion_chart(cells: pd.DataFrame, c: dict) -> alt.Chart:
    """NTSB phase (rows) x model phase (columns): sequential single hue on the row count."""
    order = sorted(set(cells["label_phase"]) | set(cells["pred_phase"]))
    peak = cells["rows"].max()
    base = alt.Chart(cells).encode(
        x=alt.X("pred_phase:N", sort=order, title="Model's phase", axis=alt.Axis(labelAngle=-40)),
        y=alt.Y("label_phase:N", sort=order, title="NTSB phase"),
        tooltip=[alt.Tooltip("label_phase:N", title="NTSB phase"), alt.Tooltip("pred_phase:N", title="Model's phase"),
                 alt.Tooltip("rows:Q", title="Sampled aircraft"),
                 alt.Tooltip("weighted:Q", title="Estimated accidents (weighted)", format=",.0f")])
    cells_layer = base.mark_rect(cornerRadius=2, stroke="transparent", strokeWidth=2).encode(
        color=alt.Color("rows:Q", scale=alt.Scale(range=c["sequential"]), legend=alt.Legend(title="Aircraft")))
    # Counts on the cells, ink chosen for the fill underneath (dark fill -> light text).
    dark_fill_is_high = c is PALETTE["light"]
    strong = alt.datum.rows > peak / 2 if dark_fill_is_high else alt.datum.rows <= peak / 2
    text = base.mark_text(fontSize=11).encode(
        text="rows:Q",
        color=alt.condition(strong, alt.value("#ffffff"), alt.value(PALETTE["light"]["ink"])))
    return styled((cells_layer + text).properties(height=420), c)


def precision_recall_chart(per_class: pd.DataFrame, c: dict) -> alt.Chart:
    """Per-category precision and recall: two series, fixed order (precision first), legend on top."""
    names = {"precision": "Precision (model said it, NTSB agrees)",
             "recall": "Recall (NTSB coded it, model caught it)"}
    df = per_class.assign(measure=per_class["metric"].map(names),
                          name=per_class["class"].map(qa.CATEGORY_NAMES))
    order = list(names.values())
    return styled(alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("name:N", title=None, sort=alt.EncodingSortField("support", op="max", order="descending"),
                axis=alt.Axis(labelLimit=320)),
        yOffset=alt.YOffset("measure:N", sort=order),
        x=alt.X("value:Q", title=None, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=alt.Color("measure:N", sort=order, scale=alt.Scale(domain=order, range=c["series"]),
                        legend=alt.Legend(title=None)),
        tooltip=[alt.Tooltip("name:N", title="Category"), alt.Tooltip("measure:N", title="Measure"),
                 alt.Tooltip("value:Q", format=".0%"), alt.Tooltip("support:Q", title="Rows behind it")],
    ).properties(height=34 * df["name"].nunique()), c)


def qa_tab(facts: pd.DataFrame, c: dict) -> None:
    st.markdown("Ask about US civil aviation accidents investigated by the NTSB, 2008 to now. "
                "The model only picks filters and writes the summary; **every number is counted from the "
                "NTSB's own coding**.")
    question = st.text_input("Question", placeholder=EXAMPLE)
    if not st.button("Ask", type="primary", disabled=not question):
        return
    if not os.environ.get("ANTHROPIC_API_KEY", "").startswith("sk-ant-"):
        st.error("No Anthropic API key found. Put ANTHROPIC_API_KEY=sk-ant-... in .env in the repo root.")
        return
    try:
        with st.spinner("Reading the question..."):
            p = plan(question)
        if p.intent == "unsupported":
            st.warning("This question can't be answered from accident counts and NTSB cause categories.")
            return
        f = p.filters
        filtered = qa.apply_filters(facts, f)
        ranked = qa.rank_causes(filtered, f.basis, top_n=6)
        examples = {r.name: qa.representatives(filtered, r.category, f.basis, n=2)
                    for r in ranked.head(3).itertuples()}
        with st.spinner("Writing the answer..."):
            text = write_answer(answer_prompt(question, f, len(filtered), ranked, examples))
    except anthropic.AuthenticationError:
        st.error("The Anthropic API rejected the key in .env.")
        return
    except anthropic.APIError as e:
        st.error(f"Anthropic API error: {e}")
        return

    st.markdown(text)
    st.caption(f"Filters: {describe(f)} · {len(filtered):,} aircraft match")
    if not ranked.empty:
        st.altair_chart(ranking_chart(ranked, c), theme=None, width="stretch")
    with st.expander("Source accidents (matching the filters, most recent first)"):
        rows = filtered.sort_values("ev_date", ascending=False).head(200)
        st.dataframe(
            rows[["ntsb_no", "ev_date", "ev_city", "ev_state", "acft_make", "acft_model", "phase", "categories",
                  "report_url"]],
            column_config={"report_url": st.column_config.LinkColumn("Report", display_text="PDF"),
                           "ntsb_no": "NTSB number", "ev_date": "Date", "categories": "Cause categories"},
            hide_index=True, width="stretch")
        st.caption(f"Accidents before Oct 2016 have no direct report link; search their NTSB number on "
                   f"[CAROL]({qa.CAROL_SEARCH}).")


def eval_tab(t: dict[str, pd.DataFrame], c: dict) -> None:
    if "eval_metrics" not in t:
        st.info("No eval results yet: run the ntsb-extraction job, then export.")
        return
    metrics = t["eval_metrics"]
    run = metrics.iloc[0]
    st.markdown(f"How well **{run.model}** (prompt {run.prompt_version}) reads accident narratives, graded "
                "against the NTSB's own coding on a stratified sample of 1,500 aircraft. Rates are weighted "
                "to estimate all accidents; *rows* is how many sampled aircraft each rests on.")
    slice_ = st.radio("Rows", list(SLICE_NAMES), format_func=SLICE_NAMES.get, horizontal=True)
    part = metrics[metrics["slice"] == slice_]

    overall = part[part["class"].isna()].set_index(["field", "metric"])
    headline = pd.DataFrame([{"Measure": name, "Value": overall.loc[key, "value"], "Rows": overall.loc[key, "support"]}
                             for key, name in METRIC_NAMES.items() if key in overall.index])
    st.dataframe(headline, column_config={"Value": st.column_config.NumberColumn(format="percent")},
                 hide_index=True, width="stretch")

    st.subheader("Phase of flight: where the model and the NTSB disagree")
    st.caption("Each cell counts sampled aircraft; the diagonal is agreement. Off-diagonal cells next to the "
               "diagonal are neighbouring phases (takeoff vs initial climb).")
    st.altair_chart(confusion_chart(t["eval_confusion_phase"], c), theme=None, width="stretch")

    st.subheader("Cause categories")
    per_class = part[(part["field"] == "categories") & part["metric"].isin(["precision", "recall"])
                     & part["class"].notna()].dropna(subset=["value"])
    st.altair_chart(precision_recall_chart(per_class, c), theme=None, width="stretch")
    with st.expander("As a table"):
        table = per_class.pivot_table(index="class", columns="metric", values="value").reset_index()
        st.dataframe(table, hide_index=True, width="stretch")

    if "eval_disagreements" in t:
        st.subheader("Disagreements to review")
        d = t["eval_disagreements"]
        kind = st.selectbox("Kind", sorted(d["kind"].unique()))
        for r in d[d["kind"] == kind].itertuples():
            with st.expander(f"{r.ev_id}: NTSB {r.label_phase} / {r.label_weather} · model {r.pred_phase} / "
                             f"{r.pred_weather}"):
                st.write(f"NTSB categories: {', '.join(r.label_categories) or 'none'}")
                st.write(f"Model categories: {', '.join(r.pred_categories) or 'none'}")
                st.text(r.narr_factual)


def main() -> None:
    st.set_page_config(page_title="NTSB accident analyzer", layout="wide")
    load_env()
    t = tables()
    if "accident_facts" not in t:
        st.error("No data in data/app. Export gold and download it (see ntsb.gold.export).")
        return
    st.title("NTSB accident analyzer")
    c = colors()
    ask, grade = st.tabs(["Ask", "Eval"])
    with ask:
        qa_tab(t["accident_facts"], c)
    with grade:
        eval_tab(t, c)


main()
