# Databricks notebook source
# MAGIC %md
# MAGIC # Verify the logged Hp30 forecasts against GFZ
# MAGIC Reads every forecast logged by `02_forecast_kp`, fetches the GFZ Hp30 of each target
# MAGIC interval and scores the verified ones (RMSE, MAE, skill vs persistence, storm POD/FAR/HSS
# MAGIC at Hp30 >= 5), gradient boosting and persistence on the same rows. Forecasts whose target interval GFZ has not
# MAGIC published yet are marked `pending`.
# MAGIC
# MAGIC Hp30 is re-fetched on every run, so re-running about a month later scores against GFZ's
# MAGIC settled values. Run it on demand or as a daily job. Output (overwritten each run):
# MAGIC `<landing>/_verification/verified_forecasts.csv` and `.../scores.csv`.
# MAGIC For confidence intervals and plots, run notebook `notebooks/11_LiveCheck` locally on the
# MAGIC downloaded `_forecasts/` folder.

# COMMAND ----------

import importlib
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
from kp_live import fetch_hp30, read_forecasts, report, verify

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "swpc")
dbutils.widgets.text("volume", "landing")

LANDING_ROOT = (f"/Volumes/{dbutils.widgets.get('catalog')}/{dbutils.widgets.get('schema')}/"
                f"{dbutils.widgets.get('volume')}")
FORECAST_DIR = f"{LANDING_ROOT}/_forecasts"
OUT_DIR = f"{LANDING_ROOT}/_verification"

# COMMAND ----------

fc = read_forecasts(FORECAST_DIR)
if fc.empty:
    print(f"no forecasts in {FORECAST_DIR} yet")
else:
    hp30 = fetch_hp30(fc["target_start"].min(), fc["target_start"].max() + pd.Timedelta(hours=1))
    v = verify(fc, hp30)
    s = report(v)
    os.makedirs(OUT_DIR, exist_ok=True)
    v.drop(columns=["features"], errors="ignore").to_csv(f"{OUT_DIR}/verified_forecasts.csv",
                                                         index=False)
    s.to_csv(f"{OUT_DIR}/scores.csv", index=False)
    print(f"\n-> {OUT_DIR}/verified_forecasts.csv, scores.csv")
