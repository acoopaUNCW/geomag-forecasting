#!/usr/bin/env python3
"""
Local check of the dashboard backfill (kp_live.backfill_forecasts), on the archived live data.
Run from the project root after notebook 00 has unpacked live_data/:
  .venv/bin/python databricks/tests/check_backfill.py

A temporary landing folder holds the archived feeds and the logged forecasts. Checks: the backfill
fills exactly the scheduled slots without a logged forecast, every record is marked as a backfill,
features only use data measured before each slot (scrambling later data changes nothing), and a
second run, after its output is written to _backfill/, adds nothing.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "databricks" / "models"))
import kp_live  # noqa: E402

DATA = ROOT / "data"
ART = kp_live.load_artifact(ROOT / "databricks" / "models" / "kp_model_v3.json")

with tempfile.TemporaryDirectory() as tmp:
    for feed in ["rtsw_mag", "rtsw_wind", "hp30"]:
        os.symlink(DATA / "live_raw" / feed, Path(tmp) / feed)
    shutil.copytree(DATA / "forecasts_logged", Path(tmp) / "_forecasts")
    (Path(tmp) / "_backfill").mkdir()

    logged = kp_live.read_forecasts(Path(tmp) / "_forecasts")
    expected = kp_live.missing_slots(logged["issued_at"], logged["issued_at"].min(), logged["issued_at"].max())
    recs = kp_live.backfill_forecasts(tmp, ART)
    got = pd.DatetimeIndex([pd.Timestamp(r["issued_at"]) for r in recs])
    assert got.equals(expected), (len(got), len(expected))
    assert all(r["backfill"] and r["reason"].startswith("backfill: fetch offline") for r in recs)
    assert all(pd.Timestamp(r["data_known_at"]) > pd.Timestamp(r["issued_at"]) for r in recs)
    have = set(logged["issued_at"])
    assert not any(t + pd.Timedelta(minutes=d) in have for t in got for d in range(6))
    status = pd.Series([r["status"] for r in recs]).value_counts().to_dict()
    partial = sum("partial: missing" in r["reason"] for r in recs)
    print(f"ok  {len(recs)} backfills = the {len(expected)} scheduled slots without a logged forecast "
          f"({got.min():%m-%d %H:%M} .. {got.max():%m-%d %H:%M}); status {status}, {partial} with partial data")

    # no look-ahead in measurement time: scramble every value measured after t - 7 min
    mag, wind = kp_live.read_landing(tmp, "rtsw_mag"), kp_live.read_landing(tmp, "rtsw_wind")
    hp30 = kp_live.read_landing(tmp, "hp30")
    t = got[len(got) // 3]
    base = kp_live.make_backfill(t, mag, wind, hp30, ART)
    cut = t - pd.Timedelta(minutes=7)
    rng = np.random.default_rng(0)
    mag2, wind2 = mag.copy(), wind.copy()
    for d, cols in ((mag2, ["bt", "bx_gsm", "by_gsm", "bz_gsm"]), (wind2, ["proton_speed", "proton_density"])):
        late = pd.to_datetime(d["time_tag"].str.slice(0, 19), utc=True) > cut
        for c in cols:
            d.loc[late, c] = rng.normal(0, 100, late.sum())
    other = kp_live.make_backfill(t, mag2, wind2, hp30, ART)
    assert base["features"] == other["features"] and base["pred_gbm"] == other["pred_gbm"]
    print(f"ok  backfill at {t:%m-%d %H:%M} ignores everything measured after t - 7 min")

    # a second run after writing the output adds nothing
    with open(Path(tmp) / "_backfill" / "backfill_test.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, default=str, separators=(",", ":")) + "\n")
    again = kp_live.backfill_forecasts(tmp, ART)
    assert again == [], len(again)
    print("ok  second run after writing _backfill/: nothing new")
