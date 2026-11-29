"""
geomag: common code for the geomag-forecasting project notebooks.

    import geomag
    X_train, y_train, train = geomag.load("train")
    X_val, y_val, val = geomag.load("val")
    scorer = geomag.Scorer(val)
    scorer.report("kNN", pred)

Sections
  data        DATA, FEATURES, load()
  features    newell_coupling(), window(), compute_features()     (notebook 02 explains them)
  models      settings, model(): notebooks 04-07 record the settings they choose
              (settings.record), later notebooks build the models from them (model("knn"))
  evaluation  CLASS_NAMES, to_class(), contingency(), Scorer      (notebook 03 explains them)

The live system keeps its own copy of the feature code (databricks/models/kp_live.py), because
Databricks imports that file on its own. Notebook 10 checks the two give identical features.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================================ data
DATA = Path(__file__).resolve().parent.parent / "data"

# the 13 features every model uses
FEATURES = ["kp_now", "minutes_into_interval",
            "bz_mean10", "bt_mean10", "speed_mean10", "density_mean10",
            "bz_mean60", "bz_mean180", "bz_std60",
            "newell_mean10", "newell_mean60", "newell_mean180", "speed_mean180"]


def load(split, dataset="lat78"):
    """One split ("train", "val" or "test") of a dataset written by notebook 02.

    Returns X (the 13 features), y (Hp30 of the next half-hour, float64) and the whole frame.
    dataset "lat78": rows with all features; "lat78gap": missing solar wind features kept as NaN.
    """
    frame = pd.read_parquet(DATA / f"{dataset}_{split}.parquet")
    return frame[FEATURES], frame["y"].to_numpy("float64"), frame


# ============================================================================ features
LATENCY = {"mag": 7, "plasma": 8}   # minutes from measurement to availability, per live feed
MIN_FRAC = 0.5                      # a window needs at least this share of valid minutes


def newell_coupling(speed, by, bz):
    """Newell et al. (2007) dPhi/dt = V^(4/3) B_T^(2/3) sin^(8/3)(theta/2), divided by 1000."""
    bt_perp = np.hypot(by, bz)
    theta = np.arctan2(by, bz)   # IMF clock angle: 0 = northward, +-pi = southward
    return speed ** (4 / 3) * bt_perp ** (2 / 3) * np.abs(np.sin(theta / 2)) ** (8 / 3) / 1e3


def window(s, w, how, latency):
    """Rolling statistic over the last w minutes, ending `latency` minutes before each minute."""
    r = s.rolling(w, min_periods=max(2, int(np.ceil(w * MIN_FRAC))))
    return getattr(r, how)().shift(latency)


def compute_features(df, kp_now, latency=LATENCY):
    """FEATURES on a complete 1-min grid spanning df.

    df: 1-min solar wind with columns bz_gsm, by_gsm, bt, speed, density.
    kp_now: last completed Hp30 on the same minutes. latency: {"mag": Lm, "plasma": Lp}.
    """
    df = df.sort_index()
    grid = pd.date_range(df.index[0], df.index[-1], freq="min", name="minute")
    df = df.reindex(grid)
    kp_now = pd.Series(np.asarray(kp_now.reindex(grid), dtype="float64"), index=grid)

    bz, by, bt = (df[c].astype("float64") for c in ("bz_gsm", "by_gsm", "bt"))
    speed, density = df["speed"].astype("float64"), df["density"].astype("float64")
    newell = newell_coupling(speed, by, bz)
    Lm, Lp = int(latency["mag"]), int(latency["plasma"])
    Ln = max(Lm, Lp)   # Newell needs both feeds: wait for the later one

    f = pd.DataFrame(index=grid)
    f["kp_now"] = kp_now
    f["minutes_into_interval"] = (grid.minute % 30).astype("float64")
    f["bz_mean10"] = window(bz, 10, "mean", Lm)
    f["bt_mean10"] = window(bt, 10, "mean", Lm)
    f["speed_mean10"] = window(speed, 10, "mean", Lp)
    f["density_mean10"] = window(density, 10, "mean", Lp)
    f["bz_mean60"] = window(bz, 60, "mean", Lm)
    f["bz_mean180"] = window(bz, 180, "mean", Lm)
    f["bz_std60"] = window(bz, 60, "std", Lm)
    f["newell_mean10"] = window(newell, 10, "mean", Ln)
    f["newell_mean60"] = window(newell, 60, "mean", Ln)
    f["newell_mean180"] = window(newell, 180, "mean", Ln)
    f["speed_mean180"] = window(speed, 180, "mean", Lp)
    return f[FEATURES]


# ============================================================================ models
class Settings:
    """Model settings chosen in notebooks 04-07, kept in model_settings.json next to this file.

    Each notebook records its choice explicitly once its sweep has shown it, e.g.
        geomag.settings.record("knn", chosen_in="05", n_neighbors=100, weights="distance")
    and later notebooks build the model with geomag.model("knn"). The file is read on every
    call, so a re-run notebook is picked up by any other kernel. It is tracked in git: a record of
    every tuning decision, and proof the settings didn't change after the test set was scored.
    """

    def __init__(self, path):
        self.path = path

    def record(self, name, chosen_in, **params):
        if name not in _BUILD:
            raise KeyError(f"unknown model {name!r}; known: {sorted(_BUILD)}")
        saved = self._read()
        saved[name] = {"chosen_in": chosen_in, "params": params}
        self.path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")

    def __getitem__(self, name):
        saved = self._read()
        if name not in saved:
            raise KeyError(f"no settings recorded for {name!r} yet: run the notebook that chooses "
                           f"them first (see the run order in the README)")
        return saved[name]["params"]

    def __repr__(self):
        return "\n".join(f"{name:22s} notebook {s['chosen_in']}: {s['params']}"
                         for name, s in self._read().items())

    def _read(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {}


settings = Settings(Path(__file__).with_name("model_settings.json"))   # the one shared instance

# Choices that are NOT tuned stay here, so they can't be lost through the file: the random seed,
# parallelism and LightGBM's row subsampling. LightGBM uses n_jobs=16: n_jobs=-1 runs about 180x
# slower on this machine.
GB_FIXED = dict(subsample=0.8, subsample_freq=1, random_state=0, n_jobs=16, verbose=-1)


def _knn(p):
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), KNeighborsRegressor(**p, algorithm="kd_tree", n_jobs=-1))


def _random_forest(p):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(**p, n_jobs=-1, random_state=0)


def _lightgbm(p):
    import lightgbm as lgb
    return lgb.LGBMRegressor(**p, **GB_FIXED)


_BUILD = {"knn": _knn, "random_forest": _random_forest,
          "gradient_boosting": _lightgbm,       # model v2, trained on lat78
          "gradient_boosting_gap": _lightgbm}   # model v3 (deployed), trained on lat78gap


def model(name):
    """A new, unfitted model of the given name, with the settings recorded for it."""
    return _BUILD[name](settings[name])


# ============================================================================ evaluation
CLASS_NAMES = ["quiet (<4)", "active (4 to <5)", "storm (5+)"]


def to_class(kp):
    """Activity class of Kp-scale values: 0 = quiet (<4), 1 = active (4 to <5), 2 = storm (5+)."""
    return np.digitize(np.asarray(kp, dtype="float64"), [4.0, 5.0])


def contingency(obs, fc):
    """Yes/no forecasts fc vs yes/no observations obs: counts, precision, recall and the Heidke
    skill score (HSS: 1 = perfect, 0 = no better than random alerts at the same rate)."""
    obs, fc = np.asarray(obs, dtype=bool), np.asarray(fc, dtype=bool)
    a, b, c, d = (fc & obs).sum(), (fc & ~obs).sum(), (~fc & obs).sum(), (~fc & ~obs).sum()
    hss = 2 * (a * d - b * c) / ((a + c) * (c + d) + (a + b) * (b + d))
    return {"hits": a, "false alarms": b, "misses": c, "correct negatives": d,
            "precision": a / (a + b) if a + b else np.nan, "recall": a / (a + c), "HSS": hss}


class Scorer:
    """Scores forecasts against the observations of one frame (validation, test or live).

    The frame needs `y` (observed Hp30 of the next half-hour, already clipped to 0-9) and `kp_now`
    (the persistence forecast). Forecasts, persistence included, are clipped to the Kp scale 0-9
    before scoring: Hp30 is open-ended and kp_now can exceed 9 in a big storm.
    """

    def __init__(self, frame):
        self.y = frame["y"].to_numpy("float64")
        self.persistence = np.clip(frame["kp_now"].to_numpy("float64"), 0, 9)
        self.index = frame.index

    def scores(self, pred):
        """RMSE, MAE and skill vs persistence (1 - MSE / MSE of persistence)."""
        pred = np.clip(pred, 0, 9)
        mse = np.mean((pred - self.y) ** 2)
        return {"RMSE": np.sqrt(mse), "MAE": np.mean(np.abs(pred - self.y)),
                "skill": 1 - mse / np.mean((self.persistence - self.y) ** 2)}

    def storm_scores(self, pred):
        """The forecast as a storm alert (>= 5) vs observed storms."""
        from sklearn.metrics import precision_recall_fscore_support
        obs, fc = self.y >= 5, np.clip(pred, 0, 9) >= 5
        p, r, f, _ = precision_recall_fscore_support(obs, fc, average="binary", zero_division=0)
        return {"storm precision": p, "storm recall": r, "storm f1": f,
                "HSS": contingency(obs, fc)["HSS"]}

    def report(self, name, pred, plot=True):
        """Scores, 3-class confusion matrix and classification report."""
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
        pred = np.clip(pred, 0, 9)
        s = self.scores(pred)
        print(f"{name}:  RMSE {s['RMSE']:.3f}   MAE {s['MAE']:.3f}   skill vs persistence {s['skill']:+.3f}\n")
        cm = confusion_matrix(to_class(self.y), to_class(pred), labels=[0, 1, 2])
        print(cm, "\n")
        print(classification_report(to_class(self.y), to_class(pred), labels=[0, 1, 2],
                                    target_names=CLASS_NAMES, digits=3, zero_division=0))
        if plot:
            ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap="Blues", values_format="d")
            plt.title(name)
            plt.show()

    def scoreboard(self, preds):
        """One row per forecast in preds {name: pred}, sorted by skill."""
        rows = {n: {**self.scores(p), **self.storm_scores(p)} for n, p in preds.items()}
        return pd.DataFrame(rows).T.sort_values("skill", ascending=False)

    # Day-block bootstrap: rows only 5 minutes apart are nearly copies of each other, so whole
    # UTC days are resampled with replacement (n_boot times) instead of single rows.
    def _daily_se(self, pred):
        """Squared error summed per UTC day, and the number of days."""
        day = pd.factorize(self.index.floor("D"))[0]
        n_days = day.max() + 1
        return np.bincount(day, (np.clip(pred, 0, 9) - self.y) ** 2, n_days), n_days

    @staticmethod
    def _day_weights(n_days, n_boot, seed):
        """(n_boot, n_days): how often each day is drawn in each resample."""
        rng = np.random.default_rng(seed)
        w = np.zeros((n_boot, n_days))
        np.add.at(w, (np.arange(n_boot)[:, None], rng.integers(0, n_days, (n_boot, n_days))), 1)
        return w

    def skill_interval(self, pred, n_boot=1000, seed=0):
        """95% interval of the skill vs persistence (day-block bootstrap)."""
        se, n_days = self._daily_se(pred)
        se_p, _ = self._daily_se(self.persistence)
        w = self._day_weights(n_days, n_boot, seed)
        return np.percentile(1 - (w @ se) / (w @ se_p), [2.5, 97.5])

    def paired_bootstrap(self, pred_a, pred_b, n_boot=1000, seed=0):
        """skill(A) - skill(B) and its 95% interval (day-block bootstrap, the same resampled days
        for both forecasts)."""
        se_a, n_days = self._daily_se(pred_a)
        se_b, _ = self._daily_se(pred_b)
        se_p, _ = self._daily_se(self.persistence)
        w = self._day_weights(n_days, n_boot, seed)
        delta = (w @ se_b - w @ se_a) / (w @ se_p)
        point = (se_b.sum() - se_a.sum()) / se_p.sum()
        return point, np.percentile(delta, [2.5, 97.5])
