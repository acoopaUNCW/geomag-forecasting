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
-- BRONZE
------------------------------------------------------------------------------------------
CREATE OR REFRESH STREAMING TABLE bronze_rtsw_mag
COMMENT 'Raw SWPC RTSW 1-min magnetometer records, one row per version (strings).'
AS SELECT *, _metadata.file_path AS _src_file
FROM STREAM read_files('${landing_root}/rtsw_mag/', format => 'json', inferColumnTypes => false);

CREATE OR REFRESH STREAMING TABLE bronze_rtsw_wind
COMMENT 'Raw SWPC RTSW 1-min plasma records, one row per version (strings).'
AS SELECT *, _metadata.file_path AS _src_file
FROM STREAM read_files('${landing_root}/rtsw_wind/', format => 'json', inferColumnTypes => false);

CREATE OR REFRESH STREAMING TABLE fetch_log
COMMENT 'One row per feed per 01_fetch_swpc run: records fetched/new/revised/skipped, newest record, status.'
AS SELECT *, _metadata.file_path AS _src_file
FROM STREAM read_files(
  '${landing_root}/_fetch_log/',
  format => 'json',
  schema => 'feed STRING, fetched_at TIMESTAMP, status STRING, n_fetched INT, n_new INT,
             n_revised INT, n_skipped INT, newest_time_tag TIMESTAMP, newest_lag_min DOUBLE,
             landing_file STRING, state_source STRING, error STRING');


CREATE OR REFRESH STREAMING TABLE bronze_forecasts
COMMENT 'One row per models/02_forecast_kp run: the logged Hp30 forecast record as written (times as ISO strings).'
AS SELECT *, _metadata.file_path AS _src_file
FROM STREAM read_files(
  '${landing_root}/_forecasts/',
  format => 'json',
  pathGlobFilter => '*.jsonl',      -- skip the task's .tmp files
  rescuedDataColumn => '_rescued_data',   -- fields added to the record later land here
  schema => 'issued_at STRING, model_version STRING, horizon_min INT, target_start STRING,
             target_end STRING, status STRING, reason STRING, kp_now DOUBLE,
             kp_now_interval STRING, kp_now_expected BOOLEAN, l1_newest STRING,
             l1_age_min DOUBLE, l1_source STRING, l1_minutes_3h INT,
             plasma_newest STRING, plasma_age_min DOUBLE,
             features MAP<STRING, DOUBLE>, pred_gbm DOUBLE,
             pred_persistence DOUBLE, run_at STRING');

-- Dashboard only: hindcasts for scheduled forecasts the job missed while the fetch was offline,
-- written by models/04_backfill_kp to their own folder. Never part of the forecast log, its
-- verification or any scoring. (models/02_forecast_kp creates the folder, so it exists even
-- before the first backfill.)
CREATE OR REFRESH STREAMING TABLE bronze_forecast_backfill
COMMENT 'Dashboard only: hindcasts for forecasts missed while the fetch was offline (models/04_backfill_kp). Not forecasts: never score them.'
AS SELECT *, _metadata.file_path AS _src_file
FROM STREAM read_files(
  '${landing_root}/_backfill/',
  format => 'json',
  pathGlobFilter => '*.jsonl',
  rescuedDataColumn => '_rescued_data',
  schema => 'issued_at STRING, model_version STRING, horizon_min INT, target_start STRING,
             target_end STRING, status STRING, reason STRING, kp_now DOUBLE,
             kp_now_interval STRING, kp_now_expected BOOLEAN, l1_newest STRING,
             l1_age_min DOUBLE, l1_source STRING, l1_minutes_3h INT,
             plasma_newest STRING, plasma_age_min DOUBLE,
             features MAP<STRING, DOUBLE>, pred_gbm DOUBLE,
             pred_persistence DOUBLE, run_at STRING, backfill BOOLEAN, data_known_at STRING');

CREATE OR REFRESH STREAMING TABLE bronze_hp30
COMMENT 'Raw GFZ Hp30 records (interval start time_tag, hp30), one row per version (strings).'
AS SELECT *, _metadata.file_path AS _src_file
FROM STREAM read_files('${landing_root}/hp30/', format => 'json', inferColumnTypes => false);
