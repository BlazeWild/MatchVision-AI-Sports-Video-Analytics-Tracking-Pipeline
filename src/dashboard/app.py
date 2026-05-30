"""Streamlit dashboard for MatchVision event and performance monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.events.event_logger import EventLogger

st.set_page_config(page_title="MatchVision Dashboard", layout="wide")
st.title("MatchVision AI Dashboard")

DB_PATH = Path(st.sidebar.text_input("Events DB", "outputs/events.db"))
BENCHMARK_PATH = Path(
    st.sidebar.text_input("Benchmark JSON", "outputs/benchmark_results/latest.json")
)

if DB_PATH.exists():
    logger = EventLogger(db_path=str(DB_PATH), evidence_dir="outputs/evidence")
    summary = logger.get_summary()

    col1, col2 = st.columns(2)
    col1.metric("Total Events", summary["total_events"])
    col2.write("Events by Type")
    col2.json(summary["events_by_type"])

    event_type = st.selectbox("Filter Event Type", ["All"] + sorted(summary["events_by_type"].keys()))
    rows = logger.list_events(limit=500, event_type=None if event_type == "All" else event_type)

    if rows:
        df = pd.DataFrame(rows)
        st.subheader("Incident Timeline")
        st.dataframe(df, use_container_width=True)

        if "event_type" in df.columns:
            st.subheader("Event Frequency")
            st.bar_chart(df["event_type"].value_counts())
    else:
        st.info("No events logged yet.")
else:
    st.warning(f"Database not found: {DB_PATH}")

if BENCHMARK_PATH.exists():
    st.subheader("Performance Snapshot")
    metrics = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    st.json(metrics)

    timing_rows = []
    for key, value in metrics.items():
        if isinstance(value, dict) and "mean" in value:
            timing_rows.append({"stage": key, **value})

    if timing_rows:
        timing_df = pd.DataFrame(timing_rows)
        st.dataframe(timing_df, use_container_width=True)
        st.line_chart(timing_df.set_index("stage")[["mean", "p95"]])
else:
    st.info(f"Benchmark file not found: {BENCHMARK_PATH}")
