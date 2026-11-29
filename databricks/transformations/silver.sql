-- SWPC real-time ETL pipeline (Lakeflow Declarative Pipelines / DLT, SQL, serverless, triggered).
--
-- Pipeline configuration key required:
--   landing_root = /Volumes/<catalog>/<schema>/landing      e.g. /Volumes/workspace/swpc/landing
-- Set the pipeline's default catalog/schema to the same <catalog>.<schema>.
--
-- Layers
--   bronze_*            raw records as landed, read as strings so a value that is sometimes int,
--                       sometimes float, never breaks the stream. 01_fetch_swpc lands only new or
--                       changed records, so bronze holds one row per record version.
--   fetch_log           one row per feed per fetch run (counts, newest record, status, error).
--   bronze_forecasts    one row per models/02_forecast_kp run (the logged forecast record).
--   silver_forecasts    forecasts typed, one row per issue time, with a `usable` flag.
--   *_hp30*             GFZ Hp30 (30-min Kp-like index): bronze -> silver_hp30_versions ->
--                       silver_hp30_latest (first-published + latest value per interval).
--   gold_hp30           Hp30 per interval with a storm-level label (dashboard).
--   gold_forecast_verification  each forecast joined to the observed Hp30 of its target.
--   silver_*_versions   streaming: bronze typed, one row per version; first_seen = when that version
--                       was first fetched. Incremental: each update processes only new bronze rows.
--                       No exact-repeat de-duplication here (that happens before landing).
--   silver_*_latest     one row per record: final values + first_available (when ANY version
--                       first appeared, i.e. the "known at" time for replay).
--   gold_l1_by_source   mag + plasma joined per spacecraft per minute (cross-calibration).
--   gold_minute         one row per minute: active spacecraft's L1 data + Kp target
--                       (first-published and final) + known_at times.
-- All timestamps are UTC instants; set spark.sql.session.timeZone=UTC when reading.
--
-- This file is one of transformations/{bronze,silver,gold}.sql; the pipeline loads the
-- whole transformations/ folder, so tables may refer to tables defined in the other files.

------------------------------------------------------------------------------------------
-- SILVER: versions (streaming; bronze already holds one row per version)
------------------------------------------------------------------------------------------
CREATE OR REFRESH STREAMING TABLE silver_rtsw_mag_versions
COMMENT 'One row per version of each (source, time_tag) magnetometer record.'
AS SELECT
  source,
  to_timestamp(time_tag)                        AS time_tag,
  date_trunc('MINUTE', to_timestamp(time_tag))  AS minute,   -- IMAP tags are hh:mm:03
  CAST(active AS BOOLEAN)                       AS active,
  CAST(bt AS DOUBLE)        AS bt,
  CAST(bx_gsm AS DOUBLE)    AS bx_gsm,
  CAST(by_gsm AS DOUBLE)    AS by_gsm,
  CAST(bz_gsm AS DOUBLE)    AS bz_gsm,
  CAST(bx_gse AS DOUBLE)    AS bx_gse,
  CAST(by_gse AS DOUBLE)    AS by_gse,
  CAST(bz_gse AS DOUBLE)    AS bz_gse,
  CAST(theta_gsm AS DOUBLE) AS theta_gsm,
  CAST(phi_gsm AS DOUBLE)   AS phi_gsm,
  CAST(overall_quality AS INT) AS mag_quality,
  to_timestamp(fetched_at)  AS first_seen
FROM STREAM(bronze_rtsw_mag)
WHERE time_tag IS NOT NULL;

CREATE OR REFRESH STREAMING TABLE silver_rtsw_wind_versions
COMMENT 'One row per version of each (source, time_tag) plasma record.'
AS SELECT
  source,
  to_timestamp(time_tag)                        AS time_tag,
  date_trunc('MINUTE', to_timestamp(time_tag))  AS minute,
  CAST(active AS BOOLEAN)                       AS active,
  CAST(proton_speed AS DOUBLE)       AS speed,
  CAST(proton_density AS DOUBLE)     AS density,
  CAST(proton_temperature AS DOUBLE) AS temperature,
  CAST(proton_vx_gsm AS DOUBLE)      AS vx_gsm,
  CAST(proton_vy_gsm AS DOUBLE)      AS vy_gsm,
  CAST(proton_vz_gsm AS DOUBLE)      AS vz_gsm,
  CAST(overall_quality AS INT)       AS plasma_quality,
  to_timestamp(fetched_at)           AS first_seen
FROM STREAM(bronze_rtsw_wind)
WHERE time_tag IS NOT NULL;

CREATE OR REFRESH STREAMING TABLE silver_hp30_versions
COMMENT 'One row per version of each GFZ Hp30 interval (GFZ revises nowcast values to definitive ones).'
AS SELECT
  to_timestamp(time_tag)    AS interval_start,
  CAST(hp30 AS DOUBLE)      AS hp30,
  to_timestamp(fetched_at)  AS first_seen
FROM STREAM(bronze_hp30)
WHERE time_tag IS NOT NULL;

------------------------------------------------------------------------------------------
-- SILVER: latest (one row per record). Versions are ordered by first_seen: a key gets at most
-- one version per fetch.
------------------------------------------------------------------------------------------
CREATE OR REFRESH MATERIALIZED VIEW silver_rtsw_mag_latest
COMMENT 'Final values of each (source, time_tag) magnetometer record + availability times.'
AS
SELECT source, time_tag, minute, v.*, first_available, last_revised, n_revisions
FROM (
  SELECT
    source, time_tag, minute,
    max_by(struct(active, bt, bx_gsm, by_gsm, bz_gsm, bx_gse, by_gse, bz_gse,
                  theta_gsm, phi_gsm, mag_quality), first_seen) AS v,
    min(first_seen) AS first_available,
    max(first_seen) AS last_revised,
    count(*) - 1    AS n_revisions
  FROM silver_rtsw_mag_versions
  GROUP BY source, time_tag, minute
);

CREATE OR REFRESH MATERIALIZED VIEW silver_rtsw_wind_latest
COMMENT 'Final values of each (source, time_tag) plasma record + availability times.'
AS
SELECT source, time_tag, minute, v.*, first_available, last_revised, n_revisions
FROM (
  SELECT
    source, time_tag, minute,
    max_by(struct(active, speed, density, temperature, vx_gsm, vy_gsm, vz_gsm,
                  plasma_quality), first_seen) AS v,
    min(first_seen) AS first_available,
    max(first_seen) AS last_revised,
    count(*) - 1    AS n_revisions
  FROM silver_rtsw_wind_versions
  GROUP BY source, time_tag, minute
);


CREATE OR REFRESH MATERIALIZED VIEW silver_hp30_latest
COMMENT 'Per 30-min interval: first-published and latest GFZ Hp30, with availability times.'
AS
SELECT
  interval_start,
  interval_start + INTERVAL 30 MINUTES AS interval_end,
  min_by(hp30, first_seen) AS hp30_first,
  max_by(hp30, first_seen) AS hp30_final,
  min(first_seen)          AS hp30_first_available,
  max(first_seen)          AS hp30_last_revised,
  count(*) - 1             AS hp30_n_revisions
FROM silver_hp30_versions
GROUP BY interval_start;

------------------------------------------------------------------------------------------
-- SILVER: forecasts (one row per issue time)
------------------------------------------------------------------------------------------
CREATE OR REFRESH MATERIALIZED VIEW silver_forecasts
COMMENT 'Logged Hp30 forecasts, typed, one row per issued_at (the latest run if a minute was run twice). usable = status ok with model predictions.'
AS
SELECT r.*, (r.status = 'ok' AND r.pred_gbm IS NOT NULL) AS usable
FROM (
  SELECT max_by(struct(
           to_timestamp(issued_at)        AS issued_at,
           to_timestamp(target_start)     AS target_start,
           to_timestamp(target_end)       AS target_end,
           horizon_min, model_version, status, reason,
           kp_now,
           to_timestamp(kp_now_interval)  AS kp_now_interval,
           kp_now_expected,
           to_timestamp(l1_newest)        AS l1_newest,
           l1_age_min, l1_source, l1_minutes_3h,
           -- added to the record 2026-11-22; null in earlier records
           to_timestamp(plasma_newest)    AS plasma_newest,
           plasma_age_min,
           pred_gbm, pred_persistence,
           features,
           to_timestamp(run_at)           AS run_at,
           _rescued_data,
           _src_file), to_timestamp(run_at)) AS r
  FROM bronze_forecasts
  WHERE issued_at IS NOT NULL
  GROUP BY issued_at
);
