# Databricks notebook source
# MAGIC %md
# MAGIC # SWPC + GFZ fetch → landing volume
# MAGIC Fetches the SWPC real-time feeds and GFZ Hp30 (last 40 days, feed `hp30`) and writes the **new or changed** records of each fetch,
# MAGIC unmodified except for two added fields (`feed`, `fetched_at`), as one JSON-lines file in a
# MAGIC Unity Catalog volume. Records identical to the last version already landed are dropped here,
# MAGIC so bronze receives only first appearances and revisions, and the pipeline does no further
# MAGIC exact-repeat de-duplication.
# MAGIC
# MAGIC All logic lives in the module `landing.py` (imported below; keep it in this folder as a
# MAGIC workspace file): feeds, record identity,
# MAGIC the per-feed state (`<landing>/_state/<feed>.json`, pruned to 3 days (hp30: 45), rebuilt from landing
# MAGIC files if lost), landing files and the fetch log (`<landing>/_fetch_log/`, one row per feed
# MAGIC per run, ingested by the pipeline as `fetch_log`). This notebook only supplies the HTTP
# MAGIC request and the one-time volume setup. `databricks/tests/check_ingest.py` tests `landing` locally.
# MAGIC
# MAGIC * Rolling windows: `rtsw_wind` / `rtsw_mag` ≈ 24 h, `hp30` 40 days. Any schedule
# MAGIC   shorter than ~24 h loses nothing; shorter intervals give finer `fetched_at`
# MAGIC   (latency) resolution, and the forecast needs the data fresh.
# MAGIC * The task fails (after writing whatever succeeded, and the fetch log) if any feed could not
# MAGIC   be fetched, so job failure notifications fire.

# COMMAND ----------

import importlib
import os
import sys

# landing.py sits next to this notebook. Serverless puts the notebook's folder on sys.path;
# the fallback adds it explicitly. reload() picks up edits to landing.py when re-running
# interactively (a scheduled run starts fresh anyway).
try:
    import landing
except ImportError:
    _nb = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    sys.path.insert(0, os.path.dirname(_nb if _nb.startswith("/Workspace") else "/Workspace" + _nb))
    import landing
landing = importlib.reload(landing)
from landing import landing_root, run_fetch

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "swpc")
dbutils.widgets.text("volume", "landing")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("volume")
LANDING_ROOT = landing_root(CATALOG, SCHEMA, VOLUME)

# COMMAND ----------

import time

import requests

HEADERS = {"User-Agent": "swpc-research-poller/1.0"}


def get_json(url, retries=3, timeout=45):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)  # gzip handled by requests
            r.raise_for_status()
            data = r.json()
            # SWPC feeds return a non-empty list; GFZ (hp30) returns a dict of lists
            if not isinstance(data, (list, dict)) or not data:
                raise ValueError(f"unexpected payload: {type(data).__name__}, len={len(data) if hasattr(data, '__len__') else '?'}")
            return data
        except Exception as e:  # network, HTTP, JSON
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{url}: failed after {retries} tries: {last}")

# COMMAND ----------

# One-time setup: schema + volume for the landing files. Skipped (no Spark) once the volume exists.
if not os.path.isdir(LANDING_ROOT):
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")

run_fetch(LANDING_ROOT, get_json)
