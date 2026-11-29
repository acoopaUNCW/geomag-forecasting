# Live Data

Data collected by the deployed live system on Databricks (see `databricks/README.md`), archived
from its volume. Unlike OMNI and GFZ, the real-time SWPC feeds keep only the last 24 hours, so
these files can't be downloaded again. They're the only copy.

Each subfolder is one archive, named by the date it was taken. Notebook `00_GetData` checks the
zips against `SHA256SUMS` and extracts them into `data/live_raw/` and `data/forecasts_logged/`.

**When archiving again, take only `rtsw_mag/`, `rtsw_wind/`, `hp30/` and `_forecasts/`. Never the
volume's `_backfill/` folder:** it holds dashboard-only hindcasts for missed forecasts (job
`geomag-backfill`), which must never reach the analysis.

## 2026-11-29

| File | Contents | Period (UTC) |
|---|---|---|
| `rtsw_mag.zip` | landing files of the SWPC real-time magnetometer feed (`rtsw_mag/*.json`) | 2026-11-17 22:57 to 2026-11-29 19:20 |
| `rtsw_wind.zip` | landing files of the SWPC real-time plasma feed (`rtsw_wind/*.json`) | 2026-11-17 22:57 to 2026-11-29 19:20 |
| `hp30.zip` | landing files of the GFZ Hp30 feed (`hp30/*.json`, the last 40 days on every fetch) | fetched 2026-11-22 04:35 to 2026-11-29 19:20 |
| `_forecasts.zip` | the forecasts the job logged (`_forecasts/*.jsonl`), models v1, v2 and v3 | 2026-11-22 02:09 to 2026-11-29 18:50 |

Landing files hold only new or changed records (repeats are dropped before landing); a few early
ones are `.jsonl`. The job stopped fetching from 2026-11-28 17:35 to 2026-11-29 18:35, which lost
62 minutes of solar wind data.

Credits: real-time solar wind from NOAA Space Weather Prediction Center (public domain); Hp30 from
GFZ German Research Centre for Geosciences, CC BY 4.0 (Yamazaki et al. 2022).
