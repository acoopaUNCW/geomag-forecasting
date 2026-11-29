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
--   gold_minute         one row per minute with L1 data: the active spacecraft's values +
--                       known_at times.
-- All timestamps are UTC instants; set spark.sql.session.timeZone=UTC when reading.
--
-- This file is one of transformations/{bronze,silver,gold}.sql; the pipeline loads the
-- whole transformations/ folder, so tables may refer to tables defined in the other files.

------------------------------------------------------------------------------------------
-- GOLD
------------------------------------------------------------------------------------------
CREATE OR REFRESH MATERIALIZED VIEW gold_l1_by_source
COMMENT 'Mag + plasma per spacecraft per minute (use for SOLAR1/IMAP/ACE cross-calibration).'
AS
SELECT
  coalesce(m.source, w.source) AS source,
  coalesce(m.minute, w.minute) AS minute,
  coalesce(m.active, w.active) AS active,
  m.bt, m.bx_gsm, m.by_gsm, m.bz_gsm, m.theta_gsm, m.phi_gsm, m.mag_quality,
  w.speed, w.density, w.temperature, w.vx_gsm, w.vy_gsm, w.vz_gsm, w.plasma_quality,
  m.first_available AS mag_known_at,
  w.first_available AS plasma_known_at
FROM silver_rtsw_mag_latest m
FULL OUTER JOIN silver_rtsw_wind_latest w
  ON m.source = w.source AND m.minute = w.minute;

CREATE OR REFRESH MATERIALIZED VIEW gold_minute
COMMENT 'One row per UTC minute with L1 data: the active spacecraft''s values + known_at.'
AS
WITH active_l1 AS (
  SELECT *
  FROM gold_l1_by_source
  WHERE active
  QUALIFY row_number() OVER (PARTITION BY minute ORDER BY source) = 1  -- guard vs. switchover overlap
)
SELECT
  a.minute,
  a.source AS l1_source,
  a.bt, a.bx_gsm, a.by_gsm, a.bz_gsm, a.theta_gsm, a.phi_gsm, a.mag_quality,
  a.speed, a.density, a.temperature, a.vx_gsm, a.vy_gsm, a.vz_gsm, a.plasma_quality,
  a.mag_known_at, a.plasma_known_at
FROM active_l1 a;

------------------------------------------------------------------------------------------
-- GOLD: Hp30 and forecast verification (dashboard)
------------------------------------------------------------------------------------------
CREATE OR REFRESH MATERIALIZED VIEW gold_hp30
COMMENT 'Observed GFZ Hp30 per 30-min interval (latest value) with a plain-language level. Storm levels follow the NOAA G-scale thresholds (Kp 5 = G1 ... 9 = G5).'
AS
SELECT
  interval_start, interval_end,
  hp30_final AS hp30,
  hp30_first,
  hp30_n_revisions,
  hp30_first_available,
  CASE WHEN hp30_final >= 9 THEN 5 WHEN hp30_final >= 8 THEN 4 WHEN hp30_final >= 7 THEN 3
       WHEN hp30_final >= 6 THEN 2 WHEN hp30_final >= 5 THEN 1 ELSE 0 END AS storm_level,
  CASE WHEN hp30_final >= 9 THEN 'G5 extreme storm'
       WHEN hp30_final >= 8 THEN 'G4 severe storm'
       WHEN hp30_final >= 7 THEN 'G3 strong storm'
       WHEN hp30_final >= 6 THEN 'G2 moderate storm'
       WHEN hp30_final >= 5 THEN 'G1 minor storm'
       WHEN hp30_final >= 4 THEN 'Active'
       ELSE 'Quiet' END AS level
FROM silver_hp30_latest;

CREATE OR REFRESH MATERIALIZED VIEW gold_forecast_backfill
COMMENT 'Dashboard only: what would have been forecast while the fetch was offline (hindcasts from models/04_backfill_kp, one row per missed issue time). Not forecasts: never score them or mix them with gold_forecast_verification.'
AS
SELECT r.*
FROM (
  SELECT max_by(struct(
           to_timestamp(issued_at)     AS issued_at,
           to_timestamp(target_start)  AS target_start,
           to_timestamp(target_end)    AS target_end,
           model_version, status, reason,
           pred_gbm, pred_persistence,
           to_timestamp(data_known_at) AS data_known_at,
           to_timestamp(run_at)        AS run_at), to_timestamp(run_at)) AS r
  FROM bronze_forecast_backfill
  WHERE issued_at IS NOT NULL AND backfill
  GROUP BY issued_at
);

CREATE OR REFRESH MATERIALIZED VIEW gold_forecast_verification
COMMENT 'One row per logged forecast with the observed Hp30 of its target interval (clipped to [0, 9] like the training target) and each model''s error. verification = verified once GFZ has published the target, else pending (observed and errors null). Score only usable AND verified rows.'
AS
SELECT v.*,
  v.pred_gbm         - v.observed AS err_gbm,
  v.pred_persistence - v.observed AS err_persistence
FROM (
  SELECT
    f.issued_at, f.target_start, f.target_end, f.model_version, f.status, f.reason, f.usable,
    f.kp_now, f.kp_now_expected, f.l1_source, f.l1_age_min, f.plasma_age_min,
    f.pred_gbm, f.pred_persistence,
    -- clip only real values: least/greatest skip NULLs, so greatest(NULL, 0) would be 0
    CASE WHEN h.hp30_final IS NOT NULL THEN least(greatest(h.hp30_final, 0), 9) END AS observed,
    CASE WHEN h.hp30_first IS NOT NULL THEN least(greatest(h.hp30_first, 0), 9) END AS observed_first,
    h.hp30_first_available AS observed_available,
    h.hp30_n_revisions     AS observed_n_revisions,
    CASE WHEN h.interval_start IS NULL THEN 'pending' ELSE 'verified' END AS verification
  FROM silver_forecasts f
  LEFT JOIN silver_hp30_latest h
    ON h.interval_start = f.target_start
) v;
