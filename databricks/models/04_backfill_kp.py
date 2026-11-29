# Databricks notebook source
# MAGIC %md
# MAGIC # Backfill missed forecasts (dashboard only)
# MAGIC When the fetch is offline, the job logs no forecasts. Once it is back, the next fetch lands
# MAGIC the solar wind measured during the gap (if the gap was under SWPC's 24 hours), so this
# MAGIC notebook can show **what would have been forecast**: for every scheduled slot
# MAGIC (:05/:20/:35/:50) between the first and the last logged forecast that has no logged forecast
# MAGIC and no backfill yet, it makes the forecast with the deployed model, from the data as the
# MAGIC system first had it after the gap (features still use only data measured before each slot).
# MAGIC
# MAGIC * Output: `<landing>/_backfill/backfill_<stamp>.jsonl`, records marked `backfill: true`. The
# MAGIC   pipeline reads them into `bronze_forecast_backfill` / `gold_forecast_backfill`, used only by
# MAGIC   the dashboard's forecast charts.
# MAGIC * **Never part of the analysis:** these are hindcasts made after the fact. They are not in
# MAGIC   `_forecasts/`, `silver_forecasts`, `gold_forecast_verification`, the report card,
# MAGIC   `03_verify_kp` or the archived `live_data/`.
# MAGIC * Safe to re-run: slots already backfilled are skipped. Run it after any fetch outage.

# COMMAND ----------

import importlib
import json
import os
import sys

import pandas as pd

# kp_live.py (a workspace file) sits next to this notebook; see 02_forecast_kp for the details.
try:
    import kp_live
except ImportError:
    _nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    sys.path.insert(0, os.path.dirname(_nb if _nb.startswith("/Workspace") else "/Workspace" + _nb))
    import kp_live
kp_live = importlib.reload(kp_live)

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "swpc")
dbutils.widgets.text("volume", "landing")
dbutils.widgets.text("model_file", "kp_model_v3.json")
dbutils.widgets.text("model_path", "")

LANDING_ROOT = (f"/Volumes/{dbutils.widgets.get('catalog')}/{dbutils.widgets.get('schema')}/"
                f"{dbutils.widgets.get('volume')}")
OUT_DIR = f"{LANDING_ROOT}/_backfill"


def resolve_model_path():
    explicit = dbutils.widgets.get("model_path").strip()
    if explicit:
        return explicit
    name = dbutils.widgets.get("model_file")
    try:  # the notebook's own workspace folder
        nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
        folder = os.path.dirname(nb if nb.startswith("/Workspace") else "/Workspace" + nb)
        if os.path.exists(f"{folder}/{name}"):
            return f"{folder}/{name}"
    except Exception:
        pass
    return f"{LANDING_ROOT}/_models/{name}"


MODEL_PATH = resolve_model_path()
print(f"model: {MODEL_PATH}")

# COMMAND ----------


def run():
    art = kp_live.load_artifact(MODEL_PATH)
    kp_live.check_artifact(art)
    recs = kp_live.backfill_forecasts(LANDING_ROOT, art)
    if not recs:
        print("nothing to backfill: every scheduled slot has a logged forecast or a backfill")
        return
    now = kp_live.utc_now()
    for r in recs:
        r["run_at"] = now.isoformat()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/backfill_{now.strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, default=str, separators=(",", ":")) + "\n")
    os.replace(path + ".tmp", path)
    df = pd.DataFrame(recs)
    partial = df["reason"].str.contains("partial: missing").sum()
    print(f"{len(df)} backfills, {df['issued_at'].min()} .. {df['issued_at'].max()}; "
          f"status {df['status'].value_counts().to_dict()}, {partial} with partial data -> {path}")


run()
