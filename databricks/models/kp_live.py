"""
kp_live: shared code for the live Hp30 forecast and its verification.

A plain Python module (workspace *file*, not a notebook): imported by `02_forecast_kp` and
`03_verify_kp`, which sit in the same folder, and locally by the notebooks
`notebooks/10_LiveModel` and `notebooks/11_LiveCheck`. Needs only numpy, pandas and the standard
library.

* `compute_features` must stay identical to `notebooks/geomag.py` (notebook 10 asserts this on
  real data).
* The model comes from a JSON artifact written by notebook 10: the gradient-boosting trees,
  evaluated here with numpy (no LightGBM needed). The artifact carries reference rows that
  `check_artifact` re-predicts on every run.
* Missing features: v1/v2 artifacts skip the forecast (status `insufficient_l1`). Artifacts with
  `allow_missing` (v3, trained with gaps kept) still forecast: gradient boosting routes NaN like
  LightGBM, status stays `ok` and `reason` lists the missing features ("partial: missing ...").
* Task: at issue time t, forecast the GFZ Hp30 of the interval containing t + 30 min (the
  half-hour after the one in progress), from the last 3 h of 1-min L1 data and the latest
  Hp30 GFZ had published by t.
"""

import datetime as dt
import json
import os
import urllib.request

import numpy as np
import pandas as pd

LATENCY_MIN = 2
MIN_FRAC = 0.5
FEATURE_COLS = [
    "kp_now", "minutes_into_interval",
    "bz_mean10", "bt_mean10", "speed_mean10", "density_mean10",
    "bz_mean60", "bz_mean180", "bz_std60",
    "newell_mean10", "newell_mean60", "newell_mean180",
    "speed_mean180",
]
HORIZON_MIN = 30
L1_LOOKBACK_MIN = 240   # a minute in the 3-h window first lands at or after it, so reading
                        # the landing files of the last 4 h captures every version of it
GFZ_URL = "https://kp.gfz.de/app/json/?start={start}&end={end}&index=Hp30"
USER_AGENT = "python-urllib (research forecast verification)"
STORM = 5.0
MODEL_KEYS = ("gbm", "persistence")


def utc_now():
    return pd.Timestamp.now(tz="UTC")


# ---------------------------------------------------------------------------- features
# Identical to notebooks/geomag.py (checked by notebook 10).

def newell_coupling(speed, by, bz, bt_perp=None):
    """Newell et al. (2007) dPhi/dt = V^(4/3) Bt_perp^(2/3) sin^(8/3)(theta/2), scaled by 1e-3."""
    if bt_perp is None:
        bt_perp = np.hypot(by, bz)
    theta = np.arctan2(by, bz)
    return speed ** (4 / 3) * bt_perp ** (2 / 3) * np.abs(np.sin(theta / 2)) ** (8 / 3) / 1e3


def _window(s, w, how, latency):
    r = s.rolling(w, min_periods=max(2, int(np.ceil(w * MIN_FRAC))))
    return getattr(r, how)().shift(latency)


def _latencies(latency):
    if isinstance(latency, dict):
        return int(latency["mag"]), int(latency["plasma"])
    return int(latency), int(latency)


def compute_features(df, kp_now, latency_min=LATENCY_MIN):
    """Return a frame with FEATURE_COLS on a complete 1-min grid spanning df.
    latency_min: int (both feeds) or {"mag": Lm, "plasma": Lp}; Newell uses the larger."""
    df = df.sort_index()
    grid = pd.date_range(df.index[0], df.index[-1], freq="min", name="minute")
    df = df.reindex(grid)
    kp_now = pd.Series(np.asarray(kp_now.reindex(grid), dtype="float64"), index=grid)

    bz, by, bt = (df[c].astype("float64") for c in ("bz_gsm", "by_gsm", "bt"))
    speed, density = df["speed"].astype("float64"), df["density"].astype("float64")
    newell = newell_coupling(speed, by, bz)
    Lm, Lp = _latencies(latency_min)
    Ln = max(Lm, Lp)

    f = pd.DataFrame(index=grid)
    f["kp_now"] = kp_now
    f["minutes_into_interval"] = (grid.minute % 30).astype("float64")
    f["bz_mean10"] = _window(bz, 10, "mean", Lm)
    f["bt_mean10"] = _window(bt, 10, "mean", Lm)
    f["speed_mean10"] = _window(speed, 10, "mean", Lp)
    f["density_mean10"] = _window(density, 10, "mean", Lp)
    f["bz_mean60"] = _window(bz, 60, "mean", Lm)
    f["bz_mean180"] = _window(bz, 180, "mean", Lm)
    f["bz_std60"] = _window(bz, 60, "std", Lm)
    f["newell_mean10"] = _window(newell, 10, "mean", Ln)
    f["newell_mean60"] = _window(newell, 60, "mean", Ln)
    f["newell_mean180"] = _window(newell, 180, "mean", Ln)
    f["speed_mean180"] = _window(speed, 180, "mean", Lp)
    return f[FEATURE_COLS]


# ---------------------------------------------------------------------------- models
class TreeEnsemble:
    """Evaluates a LightGBM regression model from booster.dump_model() with numpy."""

    def __init__(self, dump):
        self.trees = [self._flatten(t["tree_structure"]) for t in dump["tree_info"]]

    @staticmethod
    def _flatten(root):
        feat, thr, left, right, leaf, val, dleft, miss = [], [], [], [], [], [], [], []

        def add(node):
            i = len(feat)
            for lst, v in ((feat, -1), (thr, 0.0), (left, -1), (right, -1), (leaf, False),
                           (val, 0.0), (dleft, True), (miss, 0)):
                lst.append(v)
            if "leaf_value" in node:
                leaf[i], val[i] = True, float(node["leaf_value"])
                return i
            if node.get("decision_type", "<=") != "<=":
                raise ValueError(f"unsupported split type {node.get('decision_type')}")
            feat[i], thr[i] = int(node["split_feature"]), float(node["threshold"])
            dleft[i] = bool(node.get("default_left", True))
            miss[i] = {"None": 0, "Zero": 1, "NaN": 2}[node.get("missing_type", "None")]
            left[i] = add(node["left_child"])
            right[i] = add(node["right_child"])
            return i

        add(root)
        return tuple(np.array(a) for a in (feat, thr, left, right, leaf, val, dleft, miss))

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32).astype(np.float64)  # training features were float32
        n = len(X)
        out = np.zeros(n)
        rows = np.arange(n)
        for feat, thr, left, right, leaf, val, dleft, miss in self.trees:
            node = np.zeros(n, dtype=int)
            active = ~leaf[node]
            while active.any():
                nd = node[active]
                x = X[rows[active], feat[nd]]
                nan = np.isnan(x)
                go_left = np.where(nan & (miss[nd] == 0), 0.0 <= thr[nd], x <= thr[nd])
                default = (nan & (miss[nd] == 2)) | (((x == 0) | nan) & (miss[nd] == 1))
                go_left = np.where(default, dleft[nd], go_left)
                node[active] = np.where(go_left, left[nd], right[nd])
                active = ~leaf[node]
            out += val[node]
        return out


def load_artifact(path):
    with open(path, encoding="utf-8") as f:
        art = json.load(f)
    if art["feature_cols"] != FEATURE_COLS:
        raise ValueError("artifact feature list differs from kp_live.FEATURE_COLS")
    art["_gbm"] = TreeEnsemble(art["gbm"]["dump"])
    art.setdefault("latency_min", LATENCY_MIN)  # int, or {"mag": Lm, "plasma": Lp} from v2 on
    art.setdefault("allow_missing", False)      # v3 on: forecast through missing features
    return art


def predict_all(art, X):
    """Clipped forecasts for feature rows X (n x len(FEATURE_COLS)): gradient boosting, and
    persistence (kp_now) as the reference."""
    X = np.asarray(X, dtype=np.float64)
    return {
        "gbm": np.clip(art["_gbm"].predict(X), 0, 9),
        "persistence": np.clip(X[:, FEATURE_COLS.index("kp_now")], 0, 9),
    }


def check_artifact(art, tol=1e-5):
    """Re-predict the artifact's reference rows; raises if this code disagrees with training."""
    ref = art["selftest"]
    got = predict_all(art, np.array(ref["X"], dtype=float))["gbm"]  # null in the JSON -> NaN
    exp = np.array(ref["gbm"], dtype=float)
    err = np.max(np.abs(got - exp))
    if not err <= tol:   # also fails on NaN
        raise AssertionError(f"artifact self-test failed: max error {err:.2e}")
    return True


# ---------------------------------------------------------------------------- data
def _stamp(name, feed):
    """'<feed>_YYYYmmddTHHMMSSZ.jsonl' (or .json) -> UTC Timestamp, else None."""
    stem = name.rsplit(".", 1)[0]
    if not stem.startswith(feed + "_"):
        return None
    try:
        return pd.Timestamp(dt.datetime.strptime(stem[len(feed) + 1:], "%Y%m%dT%H%M%SZ"), tz="UTC")
    except ValueError:
        return None


def read_landing(root, feed, since=None, until=None):
    """All records from <root>/<feed>/ landing files stamped in [since, until]."""
    folder = os.path.join(root, feed)
    recs = []
    if not os.path.isdir(folder):
        return pd.DataFrame()
    for name in sorted(os.listdir(folder)):
        t = _stamp(name, feed)
        if t is None or (since is not None and t < since) or (until is not None and t > until):
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        recs.append(json.loads(line))
                    except ValueError:
                        pass
    return pd.DataFrame(recs)


def _latest(d, cols):
    d = d[d["time_tag"].notna()].copy()
    d["minute"] = pd.to_datetime(d["time_tag"].str.slice(0, 19), utc=True).dt.floor("min")
    d["first_seen"] = pd.to_datetime(d["fetched_at"], utc=True)
    d = d.sort_values("first_seen")
    g = d.groupby(["source", "minute"])
    out = g[cols].last()
    out["known_at"] = g["first_seen"].min()
    return out


def build_l1(mag, wind, known_by=None):
    """1-min active-spacecraft L1 frame, as transformations/gold.sql builds gold_minute.
    known_by: keep only record versions fetched at or before this time (as-known replay)."""
    if known_by is not None:
        mag = mag[pd.to_datetime(mag["fetched_at"], utc=True) <= known_by]
        wind = wind[pd.to_datetime(wind["fetched_at"], utc=True) <= known_by]
    if mag.empty and wind.empty:
        return pd.DataFrame(columns=["l1_source", "bt", "by_gsm", "bz_gsm", "speed", "density"])
    wind = wind.rename(columns={"proton_speed": "speed", "proton_density": "density"})
    m = _latest(mag, ["active", "bt", "bx_gsm", "by_gsm", "bz_gsm"]).rename(
        columns={"active": "m_active", "known_at": "mag_known_at"})
    w = _latest(wind, ["active", "speed", "density"]).rename(
        columns={"active": "w_active", "known_at": "plasma_known_at"})
    l1 = m.join(w, how="outer")
    l1["active"] = l1["m_active"].astype("boolean").fillna(l1["w_active"].astype("boolean"))
    l1 = l1[l1["active"].fillna(False).astype(bool)].reset_index().sort_values(["minute", "source"])
    l1 = l1.drop_duplicates("minute", keep="first").set_index("minute")
    l1 = l1.rename(columns={"source": "l1_source"}).drop(columns=["m_active", "w_active", "active"])
    for c in ["bt", "bx_gsm", "by_gsm", "bz_gsm", "speed", "density"]:
        l1[c] = pd.to_numeric(l1[c], errors="coerce")
    return l1


def fetch_hp30(start, end):
    """GFZ Hp30 (index = interval start, UTC) for [start, end]; requests chunked by 60 days."""
    parts, a = [], pd.Timestamp(start).floor("D")
    end = pd.Timestamp(end)
    while a <= end:
        b = min(a + pd.Timedelta(days=60), end + pd.Timedelta(days=1))
        url = GFZ_URL.format(start=a.strftime("%Y-%m-%dT%H:%M:%SZ"),
                             end=b.strftime("%Y-%m-%dT%H:%M:%SZ"))
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read())
        parts.append(pd.Series(d.get("Hp30", []),
                               index=pd.to_datetime(d.get("datetime", []), utc=True), dtype="float64"))
        a = b
    s = pd.concat(parts).sort_index() if parts else pd.Series(dtype="float64")
    s = s[~s.index.duplicated(keep="last")]
    return s[s >= 0]


# ---------------------------------------------------------------------------- forecast
def make_forecast(t, l1, hp30, art, publish_delay_min=0):
    """One forecast record for issue time t (UTC). l1: build_l1() output; hp30: published Hp30
    series (index = interval start). publish_delay_min > 0 hides intervals GFZ would not yet
    have published (used in replays)."""
    t = pd.Timestamp(t).floor("min")
    cur = t.floor("30min")
    target = (t + pd.Timedelta(minutes=HORIZON_MIN)).floor("30min")
    rec = {"issued_at": t.isoformat(), "model_version": art["version"], "horizon_min": HORIZON_MIN,
           "target_start": target.isoformat(),
           "target_end": (target + pd.Timedelta(minutes=30)).isoformat(),
           "status": "ok", "reason": None}

    ends = hp30.index + pd.Timedelta(minutes=30)
    known = hp30[ends <= t - pd.Timedelta(minutes=publish_delay_min)]
    if known.empty:
        rec.update(status="no_kp_now", reason="no published Hp30 before issue time")
        return rec
    kp_start = known.index[-1]
    rec.update(kp_now=float(known.iloc[-1]), kp_now_interval=kp_start.isoformat(),
               kp_now_expected=kp_start == cur - pd.Timedelta(minutes=30))

    window = l1.loc[(l1.index >= t - pd.Timedelta(minutes=L1_LOOKBACK_MIN)) & (l1.index <= t)]
    grid = pd.date_range(t - pd.Timedelta(minutes=L1_LOOKBACK_MIN), t, freq="min", name="minute")
    window = window.reindex(grid)
    valid = window["bz_gsm"].dropna()
    rec["l1_newest"] = valid.index[-1].isoformat() if len(valid) else None
    rec["l1_age_min"] = (t - valid.index[-1]).total_seconds() / 60 if len(valid) else None
    # plasma (speed, density) arrives later than the magnetometer: log its age separately
    pvalid = window["speed"].dropna()
    rec["plasma_newest"] = pvalid.index[-1].isoformat() if len(pvalid) else None
    rec["plasma_age_min"] = (t - pvalid.index[-1]).total_seconds() / 60 if len(pvalid) else None
    rec["l1_source"] = (window["l1_source"].dropna().iloc[-1]
                        if window["l1_source"].notna().any() else None)
    rec["l1_minutes_3h"] = int(window["bz_gsm"].iloc[-181:].notna().sum())

    feats = compute_features(window, pd.Series(rec["kp_now"], index=grid),
                             art["latency_min"]).loc[t]
    rec["features"] = {k: (None if pd.isna(v) else float(v)) for k, v in feats.items()}
    missing = list(feats.index[feats.isna()])
    if missing and not art["allow_missing"]:
        rec.update(status="insufficient_l1", reason="missing: " + ",".join(missing),
                   pred_persistence=float(np.clip(rec["kp_now"], 0, 9)))
        return rec
    preds = predict_all(art, feats.to_numpy(dtype=float)[None, :])
    rec.update({f"pred_{k}": (None if np.isnan(v[0]) else float(v[0])) for k, v in preds.items()})
    if missing:  # v3: forecast made with partial data
        rec["reason"] = "partial: missing " + ",".join(missing)
    return rec


# ---------------------------------------------------------------------------- backfill
# Dashboard only. When the fetch is offline the job logs no forecasts. Once it is back, the next
# fetch lands the missed solar wind (if the gap was under SWPC's 24 h), so models/04_backfill_kp
# can show what would have been forecast. These hindcasts go to <landing>/_backfill/, never to
# _forecasts/: nothing that scores forecasts reads them.
SCHEDULE_MINUTES = (5, 20, 35, 50)   # the job's schedule (:05/:20/:35/:50 UTC)


def missing_slots(issued, start, end, tolerance_min=5):
    """Scheduled issue times in [start, end] with no issued forecast within tolerance_min after."""
    issued = pd.DatetimeIndex(issued).floor("min")
    grid = pd.date_range(pd.Timestamp(start).floor("h"), pd.Timestamp(end), freq="min")
    slots = grid[grid.minute.isin(SCHEDULE_MINUTES) & (grid >= pd.Timestamp(start))]
    have = set(issued)
    return pd.DatetimeIndex([s for s in slots
                             if not any(s + pd.Timedelta(minutes=d) in have for d in range(tolerance_min + 1))])


def make_backfill(t, mag, wind, hp30, art, publish_delay_min=3.0):
    """Hindcast for a scheduled issue time t the job missed, from the data as the system first had
    it: per feed, the record versions landed up to its first fetch after t (one fetch run writes
    its feeds seconds apart). hp30: the hp30 landing records. Features still use only data
    measured before t minus the latency. None if a feed has no fetch after t yet."""
    t = pd.Timestamp(t)
    when = {name: pd.to_datetime(d["fetched_at"], utc=True)
            for name, d in (("mag", mag), ("wind", wind), ("hp30", hp30))}
    first = {name: s[s > t].min() for name, s in when.items()}
    if any(pd.isna(v) for v in first.values()):
        return None
    known_by = max(first.values())
    lo = t - pd.Timedelta(minutes=L1_LOOKBACK_MIN + 5)   # a window minute first lands after it
    l1 = build_l1(mag[(when["mag"] >= lo) & (when["mag"] <= first["mag"])],
                  wind[(when["wind"] >= lo) & (when["wind"] <= first["wind"])])
    h = hp30[when["hp30"] <= first["hp30"]]
    h = h.assign(t=pd.to_datetime(h["time_tag"], utc=True),
                 seen=pd.to_datetime(h["fetched_at"], utc=True)).sort_values("seen")
    known_hp30 = h.groupby("t")["hp30"].last().astype(float).sort_index()
    rec = make_forecast(t, l1, known_hp30, art, publish_delay_min=publish_delay_min)
    note = f"backfill: fetch offline; data as fetched at {known_by:%Y-%m-%dT%H:%M:%SZ}"
    rec.update(backfill=True, data_known_at=known_by.isoformat(),
               reason=note + (f"; {rec['reason']}" if rec.get("reason") else ""))
    return rec


def backfill_forecasts(root, art, start=None, end=None):
    """Hindcasts for every scheduled slot between the first and the last logged forecast (or
    [start, end]) that has neither a logged forecast nor a backfill yet."""
    logged = read_forecasts(os.path.join(root, "_forecasts"))
    if logged.empty:
        return []
    done = read_forecasts(os.path.join(root, "_backfill"))
    start = logged["issued_at"].min() if start is None else pd.Timestamp(start)
    end = logged["issued_at"].max() if end is None else pd.Timestamp(end)
    issued = list(logged["issued_at"]) + (list(done["issued_at"]) if not done.empty else [])
    slots = missing_slots(issued, start, end)
    if len(slots) == 0:
        return []
    mag, wind, hp30 = read_landing(root, "rtsw_mag"), read_landing(root, "rtsw_wind"), read_landing(root, "hp30")
    recs = [make_backfill(t, mag, wind, hp30, art) for t in slots]
    return [r for r in recs if r is not None]


# ---------------------------------------------------------------------------- verification
def read_forecasts(folder):
    rows = []
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".jsonl"):
                with open(os.path.join(folder, name), encoding="utf-8") as f:
                    rows += [json.loads(l) for l in f if l.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("issued_at", "target_start"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df.sort_values("issued_at").drop_duplicates("issued_at", keep="last")


def verify(forecasts, hp30):
    """Attach the observed Hp30 of each target interval (clipped to [0, 9])."""
    v = forecasts.copy()
    v["observed"] = np.clip(hp30.reindex(v["target_start"]).to_numpy(), 0, 9)
    v["verification"] = np.where(v["observed"].notna(), "verified", "pending")
    return v


def scores(v):
    """Metrics on verified forecasts (the same rows for gradient boosting and persistence)."""
    ok = v[(v["verification"] == "verified") & (v["status"] == "ok")]
    ok = ok.dropna(subset=[f"pred_{k}" for k in MODEL_KEYS if f"pred_{k}" in ok])
    if ok.empty:
        return pd.DataFrame(), ok
    y = ok["observed"].to_numpy()
    mse_p = np.mean((ok["pred_persistence"].to_numpy() - y) ** 2)
    rows = []
    for k in MODEL_KEYS:
        p = ok[f"pred_{k}"].to_numpy()
        obs, fc = y >= STORM, p >= STORM
        a, b, c, d = (fc & obs).sum(), (fc & ~obs).sum(), (~fc & obs).sum(), (~fc & ~obs).sum()
        den = (a + c) * (c + d) + (a + b) * (b + d)
        rows.append({
            "model": k, "n": len(ok), "rmse": np.sqrt(np.mean((p - y) ** 2)),
            "mae": np.mean(np.abs(p - y)), "skill_vs_persistence": 1 - np.mean((p - y) ** 2) / mse_p,
            "n_storm_obs": int(a + c), "pod": a / (a + c) if a + c else np.nan,
            "far": b / (a + b) if a + b else np.nan, "hss": 2 * (a * d - b * c) / den if den else np.nan,
        })
    return pd.DataFrame(rows), ok


def report(v):
    total = len(v)
    print(f"forecasts: {total}, verified: {(v['verification'] == 'verified').sum()}, "
          f"pending: {(v['verification'] == 'pending').sum()}, "
          f"status: {v['status'].value_counts().to_dict()}")
    if "l1_age_min" in v:
        print(f"L1 data age at issue (min): median {v['l1_age_min'].median():.1f}, "
              f"90th pct {v['l1_age_min'].quantile(0.9):.1f}; "
              f"kp_now was the expected interval in "
              f"{v['kp_now_expected'].dropna().astype(bool).mean():.0%} of forecasts")
    s, ok = scores(v)
    if s.empty:
        print("no verified forecasts yet")
        return s
    partial = ok["reason"].fillna("").str.startswith("partial") if "reason" in ok else pd.Series(False, index=ok.index)
    print(f"\nverified forecasts: {len(ok)}, {int(partial.sum())} of them made with partial data "
          f"({ok['issued_at'].min():%Y-%m-%d %H:%M} .. {ok['issued_at'].max():%Y-%m-%d %H:%M} UTC)")
    print(s.round(3).to_string(index=False))
    return s
