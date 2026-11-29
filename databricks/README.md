# Live System on Databricks Free Edition

Every 15 minutes: fetch the real-time solar wind and Hp30 feeds, forecast the Hp30 of the next half-hour, update the bronze / silver / gold tables, refresh the dashboard.

Everything here is deployed as one **Databricks Asset Bundle** (`databricks.yml`, `resources/`).

```
Job "geomag-live" (:05/:20/:35/:50 UTC), tasks in order:

fetch      ingest/01_fetch_swpc ──► <landing>/<feed>/*.json        new/changed records only; feeds rtsw_wind,
                                │                                  rtsw_mag (NOAA SWPC), hp30 (GFZ)
                                ├──► <landing>/_fetch_log/*.jsonl  one row per feed per run
                                └◄─► <landing>/_state/<feed>.json  dedup state
forecast   models/02_forecast_kp ─► <landing>/_forecasts/*.jsonl   one forecast record per run
pipeline   transformations/      bronze.sql : bronze_* (incl. bronze_hp30), fetch_log, bronze_forecasts
                                 silver.sql : silver_*_versions (streaming) → silver_*_latest, silver_forecasts
                                 gold.sql   : gold_l1_by_source → gold_minute, gold_hp30,
                                              gold_forecast_verification (forecast vs observed),
                                              gold_forecast_backfill (dashboard only)
dashboard  src/                  AI/BI dashboard on the gold tables

Job "geomag-verify" (on demand): models/03_verify_kp ─► <landing>/_verification/*.csv
Job "geomag-backfill" (on demand, after an outage): models/04_backfill_kp ─► <landing>/_backfill/*.jsonl
                                   → bronze_forecast_backfill → gold_forecast_backfill → dashboard only
```

`<landing>` is the volume `/Volumes/<catalog>/<schema>/<volume>`. The bundle passes catalog, schema and volume to the notebooks and the pipeline (variables in `databricks.yml`, defaults: schema `geomag`, volume `landing`).

**The catalog name and warehouse id are not in this repository**. Set them for every bundle command: `--var="catalog=<your catalog>" --var="warehouse_id=<your warehouse id>"`. `src/geomagnetic_activity_hp30_forecast.lvdash.json` uses the placeholder values `<catalog>.<schema>`.Replace these placeholders with the appropriate values (schema=`geomag` unless you changed it) before deploying the bundle. Be sure to set the values back to their placeholders before committing any changes to this file.

## Layout

| Path | Contents | In the workspace |
|---|---|---|
| `databricks.yml` | the bundle: name, variables (catalog, schema, volume, schedule state), target `prod` | |
| `resources/geomag_jobs.yml` | jobs `geomag-live` (fetch → forecast → pipeline), `geomag-verify` and `geomag-backfill` | jobs |
| `resources/geomag_pipeline.yml` | pipeline `geomag-pipeline` (serverless, triggered), its source files and `landing_root` | pipeline |
| `resources/geomag_dashboard.yml` | dashboard queries and widget definitions | dashboard |
| `ingest/` | `landing.py` (module: feeds, record identity, `FeedState`, landing files, fetch log, one fetch run), `01_fetch_swpc.py` (notebook: HTTP + setup) | `landing.py` as a **file**, the notebook as a notebook |
| `models/` | `kp_live.py` (module: features, model, data, backfill, verification), `02_forecast_kp.py` (forecast task), `03_verify_kp.py` (verification), `04_backfill_kp.py` (dashboard backfill), `kp_model_v3.json` (the model) | `kp_live.py` and the `.json` as **files**, the three notebooks as notebooks |
| `transformations/` | `bronze.sql`, `silver.sql`, `gold.sql`: the pipeline's source; it loads the whole folder | files |

`tests/` holds local checks only; the bundle doesn't upload it. `bundle deploy` uploads the rest to the bundle's folder in your workspace (`/Workspace/Users/<you>/.bundle/geomag-live/prod/files/`).

**Modules vs notebooks.** `landing.py` and `kp_live.py` are plain Python modules; the notebooks `import` them from their own folder, so each module must sit next to the notebooks that use it. Databricks decides by the first line: a `.py` file starting with `# Databricks notebook source`
becomes a notebook, anything else stays a file (this holds for `bundle deploy` too). The notebooks reload the modules on every run, so editing a module and re-running a notebook picks up the change. The folders share data only through the volume (`kp_live` has its own small read-only landing-file reader; `tests/check_ingest.py` checks it reads what `landing` writes).

**Where the model comes from.** `models/kp_model_v3.json` is written by the notebook `notebooks/10_LiveModel`, which also checks that `kp_live` reproduces the training code exactly. `kp_live` keeps its own copy of the feature code because Databricks imports it on its own. The forecast notebook finds the model next to itself in the bundle's `models/` folder.

## Local Checks (No Databricks Needed)

They use the live data archived from the volume, kept in the repository under `live_data/` and unpacked into `data/` by notebook `00_GetData`. To archive again, download the volume folders `rtsw_mag/`, `rtsw_wind/`, `hp30/` and `_forecasts/` as zips into a new `live_data/<date>/` with a `SHA256SUMS` file, and point notebook 00 at it. **Never archive `_backfill/` into `live_data/`:** backfills are for the dashboard only and must not reach the analysis.

From the project root:
* `.venv/bin/python databricks/tests/check_ingest.py`: state rebuild on the exported landing files, `FeedState` unit tests, the landing-file reader, the GFZ Hp30 feed.
* `.venv/bin/python databricks/tests/check_backfill.py`: the dashboard backfill on the archived data fills exactly the missed slots (144: 2026-11-23 and 2026-11-28/29), marks them, uses no data measured after each slot, and a second run adds nothing.
* `notebooks/10_LiveModel`: exports the model and checks the live code against training (features, trees, one forecast end to end, a forecast with missing data).
* `notebooks/11_LiveCheck`: replays the forecast task over exported landing files and scores the logged forecasts. Run it before deploying a changed model or `kp_live.py`.

Feeds: `rtsw_wind`, `rtsw_mag` (≈24 h rolling window, sources SOLAR1/IMAP/ACE) and `hp30` (the last 40 days from GFZ, so its later revisions are captured). **Any fetch gap longer than ~24 h loses solar wind data;** the SWPC feeds can't be re-downloaded later.

## Duplicate Policy

Each fetch overlaps the previous ones almost entirely, so nearly every record in a payload is an exact repeat. Repeats carry no information beyond "still unchanged at time X", so:

* **Repeats are dropped before landing.** `01_fetch_swpc` keeps, per feed, a JSON file `_state/<feed>.json` mapping each record key to the hash of its last landed version (pruned to 3 days; hp30 45 days) and lands only new or revised records, with no file at all when nothing changed. If the state file is lost or unreadable, it is rebuilt from the landing files, so nothing is re-landed.
* **Bronze holds one row per record version**, raw and unmodified apart from `feed`/`fetched_at`.
* **The fetch log records what each fetch saw** (`fetch_log` table: counts fetched / new / revised / skipped, newest record and its lag, status, error).
* **Silver does not de-duplicate again.** The `_versions` tables are streaming tables that only type the bronze rows, so each pipeline update processes only new rows. The one gap: a crash in the few milliseconds between writing a landing file and its state file re-lands that fetch once, which only over-counts `n_revisions` for those records.

## Deploying with the Bundle

What the bundle manages: the files, the two jobs and the pipeline (with its tables). What it doesn't: the catalog, schema and volume, which already exist. So `databricks bundle destroy` can't delete the landing files; it does drop the pipeline's tables, which a new deploy rebuilds
from those files.

Run the commands from this folder (`databricks/`), with a CLI profile for your workspace (`-p <profile>`, or set `host` in `databricks.yml`).

### Later Changes

Edit the files here and run `databricks bundle deploy`: it updates the uploaded files, the jobs and the pipeline in place. Before deploying a changed model or `kp_live.py`, run notebooks 10 and 11 locally. A change to `bronze_forecasts`' explicit schema needs a full refresh of that table.

If daily-quota warnings appear, give the pipeline its own slower schedule instead of the `pipeline` task: fetch frequency sets the time resolution of `first_seen` / `known_at`, the pipeline schedule only how fresh the tables are.

### Backfill (Dashboard Only)

When the fetch is offline, the job logs no forecasts. If the outage was shorter than SWPC's 24 hours, the next fetch still lands the solar wind measured during it, so the job `geomag-backfill` (`models/04_backfill_kp`) can show **what would have been forecast**:

* It fills every scheduled slot (:05/:20/:35/:50) between the first and the last logged forecast that has no logged forecast and no backfill yet, with the deployed model and the data as the system first had it after the outage. Features still use only data measured before each slot; `kp_now` is the Hp30 version first landed. Then it runs a pipeline update.
* Records go to `<landing>/_backfill/` with `backfill: true`, `data_known_at` and a `reason` starting "backfill: fetch offline", and from there to `bronze_forecast_backfill` and `gold_forecast_backfill`. The dashboard draws them as their own series, "Backfill (fetch offline)".
* **They are hindcasts, not forecasts:** they never go to `_forecasts/`, `silver_forecasts`, `gold_forecast_verification`, the report card, `03_verify_kp`, notebook 11 or `live_data/`. Nothing that scores the system can see them.
* **Run it after every outage** (once the job is fetching again): it is safe to re-run and only fills slots it hasn't filled. An outage longer than 24 hours loses the solar wind beyond 24 h; those backfills are made with partial data and say so in `reason`.

### Verification

Run `geomag-verify` whenever you want scores (`databricks bundle run geomag_verify`). Run it again about a month later to score against GFZ's settled Hp30 values. `gold_forecast_verification` updates itself as GFZ revises.

## Timing and History

**Why the timing matters.** The forecast needs the freshest data: the model expects magnetometer data 7 minutes old and plasma data 8 minutes old, so the forecast runs right after the fetch. Running at :05/:35 also lets GFZ publish the Hp30 interval that just closed, so `kp_now` is the interval the model expects. With missing data the v3 model still forecasts; its record says `reason = 'partial: missing ...'`.

## Checks

```sql
USE CATALOG <catalog>; USE SCHEMA <schema>;   -- your catalog and the bundle's schema (default geomag)

-- Fetch health: last runs per feed (failures, counts, data freshness)
SELECT feed, fetched_at, status, n_fetched, n_new, n_revised, newest_lag_min, state_source, error
FROM fetch_log
QUALIFY row_number() OVER (PARTITION BY feed ORDER BY fetched_at DESC) <= 4
ORDER BY feed, fetched_at DESC;

-- Fetch gaps longer than 30 min in the last day (any gap > 24 h loses solar wind data)
SELECT feed, prev_fetch, fetched_at, timestampdiff(MINUTE, prev_fetch, fetched_at) AS gap_min
FROM (SELECT feed, fetched_at, lag(fetched_at) OVER (PARTITION BY feed ORDER BY fetched_at) AS prev_fetch
      FROM fetch_log WHERE status = 'ok')
WHERE fetched_at > current_timestamp() - INTERVAL 1 DAY
  AND timestampdiff(MINUTE, prev_fetch, fetched_at) > 30;

-- Forecasts per day: how many were made with partial data
SELECT date(issued_at) AS day, count(*) AS forecasts,
       count_if(reason LIKE 'partial%') AS partial, count_if(NOT usable) AS not_usable
FROM silver_forecasts GROUP BY 1 ORDER BY 1 DESC;

-- Gaps: minutes of the last day with active-L1 magnetometer and plasma data (1,440 = complete)
SELECT count(*) minutes, count(bz_gsm) with_bz, count(speed) with_speed
FROM gold_minute WHERE minute > current_timestamp() - INTERVAL 1 DAY;

-- Exact repeats in bronze (a version identical to the previous version of the same record).
-- Should be 0. Values that differ from the previous one but match an older one (A -> B -> A) are
-- legitimate. Remove _rescued_data from EXCEPT if the table has none.
WITH v AS (
  SELECT source, time_tag, fetched_at,
         sha1(to_json(struct(* EXCEPT (feed, fetched_at, _src_file, _rescued_data)))) AS h
  FROM bronze_rtsw_wind)
SELECT count(*) AS versions, count_if(h = prev_h) AS exact_repeats
FROM (SELECT *, lag(h) OVER (PARTITION BY source, time_tag ORDER BY fetched_at) AS prev_h FROM v);

-- Latency of the active L1 stream (resolution = fetch interval)
SELECT percentile(timestampdiff(SECOND, minute, mag_known_at) / 60.0, array(0.5, 0.9, 0.99)) AS lag_min
FROM gold_minute WHERE mag_known_at IS NOT NULL;
```

## Notes

* Timestamps are UTC instants; run `SET spark.sql.session.timeZone = UTC` before reading them.
* The target is GFZ Hp30, not SWPC's 1-min estimated Kp: that is a running estimate of the current 3-hour Kp (it restarts every 3 h), not a half-hour activity index.
* For a replay, a forecast issued at time T may use only rows with `*_known_at <= T`.
* The landing files are the permanent raw record of every record version; every table can be rebuilt from them with a full refresh. Don't put repeat-containing files back into the feed folders: silver would count them as extra versions.
* Landing files are JSON lines named `<feed>_<stamp>.json` (a few early ones are `.jsonl`; every reader accepts both). **Never rename landed files:** the pipeline tracks files by path, so a renamed file would be ingested again.
