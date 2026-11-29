# Databricks notebook source
# MAGIC %md
# MAGIC # Live Hp30 forecast (runs right after `ingest/01_fetch_swpc`)
# MAGIC At issue time t (now, to the minute) forecasts the **GFZ Hp30 of the half-hour interval
# MAGIC containing t + 30 min**, i.e. the interval after the one in progress, with the frozen
# MAGIC gradient boosting model (persistence logged next to it as the reference) and logs it
# MAGIC **before** the outcome is known. `03_verify_kp` scores the log once GFZ publishes the target intervals.
# MAGIC
# MAGIC * L1 data: the landing files written in the last 4 h (every version of every minute in the
# MAGIC   3-h feature windows), active spacecraft per minute as in `gold_minute`. Run this task
# MAGIC   right after the fetch so the data is ~7-8 min old, as the models were trained to expect.
# MAGIC * kp_now: the latest Hp30 GFZ has published (interval end <= t). Schedule the job at
# MAGIC   :05/:20/:35/:50 so the interval that just closed is usually out.
# MAGIC * Model: `<model_file>` from notebook `notebooks/10_LiveModel`, looked up next to this
# MAGIC   notebook (workspace `models/` folder), then in `<landing>/_models/`; or any path given in
# MAGIC   the `model_path` widget. Its built-in
# MAGIC   reference rows are re-predicted on every run; a mismatch fails the task.
# MAGIC * Output: one file per run, `<landing>/_forecasts/forecast_<stamp>.jsonl` (outside the
# MAGIC   folders the pipeline reads). A run with missing inputs still writes a record with
# MAGIC   `status` explaining why, so gaps are visible.

# COMMAND ----------

import importlib
import json
import os
import sys

import pandas as pd

# kp_live.py (a workspace file) sits next to this notebook. Serverless puts the notebook's
# folder on sys.path; the fallback adds it explicitly. reload() picks up edits to kp_live.py
# when re-running interactively (a scheduled run starts fresh anyway).
try:
    import kp_live
except ImportError:
    _nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    sys.path.insert(0, os.path.dirname(_nb if _nb.startswith("/Workspace") else "/Workspace" + _nb))
    import kp_live
kp_live = importlib.reload(kp_live)
from kp_live import (L1_LOOKBACK_MIN, MODEL_KEYS, build_l1, check_artifact, fetch_hp30,
                     load_artifact, make_forecast, read_landing, utc_now)

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "swpc")
dbutils.widgets.text("volume", "landing")
dbutils.widgets.text("model_file", "kp_model_v3.json")
# Optional full path to the model. Empty = <model_file> next to this notebook (workspace
# models/ folder) if it exists there, else <landing>/_models/<model_file> in the volume.
dbutils.widgets.text("model_path", "")

LANDING_ROOT = (f"/Volumes/{dbutils.widgets.get('catalog')}/{dbutils.widgets.get('schema')}/"
                f"{dbutils.widgets.get('volume')}")


def resolve_model_path():
    explicit = dbutils.widgets.get("model_path").strip()
    if explicit:
        return explicit
    name = dbutils.widgets.get("model_file")
    try:  # the notebook's own workspace folder
        nb = (dbutils.notebook.entry_point.getDbutils().notebook().getContext()
              .notebookPath().get())
        folder = os.path.dirname(nb if nb.startswith("/Workspace") else "/Workspace" + nb)
        if os.path.exists(f"{folder}/{name}"):
            return f"{folder}/{name}"
    except Exception:
        pass
    return f"{LANDING_ROOT}/_models/{name}"


MODEL_PATH = resolve_model_path()
print(f"model: {MODEL_PATH}")
OUT_DIR = f"{LANDING_ROOT}/_forecasts"

# COMMAND ----------


def write_record(rec, t):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/forecast_{t.strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str, separators=(",", ":")) + "\n")
    os.replace(tmp, path)
    return path


def run():
    t = utc_now().floor("min")
    # The pipeline also reads <landing>/_backfill/ (models/04_backfill_kp); the folder has to
    # exist before the first backfill, or the pipeline update fails.
    os.makedirs(f"{LANDING_ROOT}/_backfill", exist_ok=True)
    art = load_artifact(MODEL_PATH)
    check_artifact(art)

    since = t - pd.Timedelta(minutes=L1_LOOKBACK_MIN + 5)
    l1 = build_l1(read_landing(LANDING_ROOT, "rtsw_mag", since=since),
                  read_landing(LANDING_ROOT, "rtsw_wind", since=since))
    error = None
    try:
        hp30 = fetch_hp30(t - pd.Timedelta(hours=6), t)
    except Exception as e:  # GFZ unreachable: still log the attempt
        hp30, error = pd.Series(dtype="float64"), f"GFZ fetch failed: {e}"[:500]

    rec = make_forecast(t, l1, hp30, art)
    if error:
        rec.update(status="error", reason=error)
    rec["run_at"] = utc_now().isoformat()
    path = write_record(rec, t)

    print(f"issued {rec['issued_at']} -> target {rec['target_start']} .. {rec['target_end']}  "
          f"status={rec['status']} {rec.get('reason') or ''}")
    print(f"kp_now {rec.get('kp_now')} (interval {rec.get('kp_now_interval')}, expected: "
          f"{rec.get('kp_now_expected')}), L1 {rec.get('l1_source')} newest {rec.get('l1_newest')} "
          f"({rec.get('l1_age_min')} min old)")
    print("predictions: " + ", ".join(f"{k} {rec.get('pred_' + k)}" for k in MODEL_KEYS))
    print(f"-> {path}")
    if error:
        raise RuntimeError(error)


run()
