"""
landing: shared ingest code (feeds, record identity, state, landing files, fetch log).

A plain Python module (workspace *file*, not a notebook): imported by `01_fetch_swpc`, which
sits in the same folder, and locally by `databricks/tests/check_ingest.py`. Standard library only, no
`dbutils`/Spark, so all of it can be tested outside Databricks.

* Record identity (`rec_key`, `rec_hash`) decides what counts as new or revised. It is defined
  only here: changing it would make every record look new and re-land the whole 24-h window
  once (silver would count the copies as extra versions).
* `FeedState`: per feed, `{rec_key: [rec_hash, time_tag]}` of the last landed version, stored in
  `<landing>/_state/<feed>.json`, pruned to `KEEP_STATE_DAYS`, written atomically, rebuilt from
  the landing files if missing or unreadable.
* `run_fetch`: one fetch run over all feeds. Per feed: fetch -> select new/revised -> landing
  file (only if something changed) -> state file; then one fetch-log file per run. A crash
  between a landing file and its state file re-lands that fetch once (only effect: over-counted
  `n_revisions` for those records).
* Feeds: the three SWPC JSON feeds (fixed URLs, lists of records) and GFZ Hp30 (`hp30`). A feed
  config may give `url` as a function of the fetch time, a `parse` function turning the payload
  into a list of records, and its own state retention `keep_days`.
"""

import datetime as dt
import hashlib
import json
import os
import shutil

BASE_URL = "https://services.swpc.noaa.gov/json/"
SWPC_FEEDS = {
    "rtsw_wind": {"url": BASE_URL + "rtsw/rtsw_wind_1m.json", "key": ("source", "time_tag")},
    "rtsw_mag": {"url": BASE_URL + "rtsw/rtsw_mag_1m.json", "key": ("source", "time_tag")},
}
ADDED_FIELDS = ("feed", "fetched_at")   # added to every landed record; not part of its identity
KEEP_STATE_DAYS = 3                     # > longest SWPC feed window (24 h)

# GFZ Hp30 (half-hourly Kp-like index, CC BY 4.0). GFZ revises its nowcast values when the
# definitive Kp is released (about 2-4 weeks later), so each run re-reads the last
# HP30_WINDOW_DAYS; the dedup lands only new or changed intervals. time_tag = interval start.
GFZ_URL = "https://kp.gfz.de/app/json/?start={start}&end={end}&index=Hp30"
HP30_WINDOW_DAYS = 40
HP30_KEEP_DAYS = 45                     # > HP30_WINDOW_DAYS, or old intervals would re-land
# Landing files are JSON lines named <feed>_<stamp>.json, matching the deployment's history. The
# first run of the consolidated fetch (Nov 2026) wrote .jsonl; readers accept both. Never rename
# landed files: the pipeline tracks files by path and would ingest a renamed file again.
LANDING_EXT = ".json"
READ_EXTS = (".json", ".jsonl")
STATE_SUBDIR, LOG_SUBDIR = "_state", "_fetch_log"


def landing_root(catalog, schema, volume):
    return f"/Volumes/{catalog}/{schema}/{volume}"


# ---------------------------------------------------------------------------- record helpers
def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def stamp(t):
    return t.strftime("%Y%m%dT%H%M%SZ")


def parse_tag(tag):
    """SWPC time_tag ('2026-11-20T12:34:00', sometimes with fractions) -> aware UTC datetime."""
    try:
        return dt.datetime.fromisoformat(str(tag)[:19]).replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def rec_key(rec, key_fields):
    return "|".join(str(rec.get(k)) for k in key_fields)


def rec_hash(rec):
    return hashlib.sha1(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def hp30_url(now):
    """GFZ request for the last HP30_WINDOW_DAYS (from midnight) up to now."""
    start = (now - dt.timedelta(days=HP30_WINDOW_DAYS)).replace(hour=0, minute=0, second=0,
                                                                microsecond=0)
    return GFZ_URL.format(start=iso(start), end=iso(now))


def parse_hp30(payload):
    """GFZ's parallel lists {"datetime": [...], "Hp30": [...]} -> [{"time_tag", "hp30"}].
    Missing values (None or negative: interval not published yet) are skipped, so a value's
    first appearance counts as new rather than as a revision."""
    if not isinstance(payload, dict) or "datetime" not in payload or "Hp30" not in payload:
        keys = list(payload) if isinstance(payload, dict) else type(payload).__name__
        raise ValueError(f"unexpected GFZ payload: {keys}")
    tags, vals = payload["datetime"], payload["Hp30"]
    if len(tags) != len(vals):
        raise ValueError(f"GFZ payload: {len(tags)} datetimes vs {len(vals)} values")
    return [{"time_tag": t, "hp30": v} for t, v in zip(tags, vals)
            if t and v is not None and v >= 0]


FEEDS = {
    **SWPC_FEEDS,
    "hp30": {"url": hp30_url, "parse": parse_hp30, "key": ("time_tag",),
             "keep_days": HP30_KEEP_DAYS},
}


def feed_url(cfg, now):
    return cfg["url"](now) if callable(cfg["url"]) else cfg["url"]


def core_record(rec):
    """The record as SWPC sent it (without the fields added at landing)."""
    return {k: v for k, v in rec.items() if k not in ADDED_FIELDS}


def file_stamp(name, feed):
    """'<feed>_YYYYmmddTHHMMSSZ.json' (or .jsonl) -> aware UTC datetime, else None."""
    prefix = f"{feed}_"
    ext = next((e for e in READ_EXTS if name.endswith(e)), None)
    if not name.startswith(prefix) or ext is None:
        return None
    try:
        return dt.datetime.strptime(name[len(prefix):-len(ext)], "%Y%m%dT%H%M%SZ").replace(
            tzinfo=dt.timezone.utc)
    except ValueError:
        return None


def iter_landing_records(root, feed, since=None):
    """Yield the parsed records of <root>/<feed>/ landing files (stamped >= since) in time order."""
    folder = os.path.join(root, feed)
    if not os.path.isdir(folder):
        return
    # sort by stamp, not name, so .json and .jsonl files interleave correctly
    named = [(file_stamp(n, feed), n) for n in os.listdir(folder)]
    for t, name in sorted((t, n) for t, n in named if t is not None):
        if since is not None and t < since:
            continue
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            for line in f:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


# ---------------------------------------------------------------------------- state
class FeedState:
    """Last landed version of every record key of one feed."""

    def __init__(self, root, feed, key_fields, keep_days=KEEP_STATE_DAYS):
        self.root, self.feed, self.key_fields, self.keep_days = root, feed, key_fields, keep_days
        self.entries = {}       # {rec_key: [rec_hash, time_tag]}
        self.source = None      # where load() got the state from

    @property
    def path(self):
        return os.path.join(self.root, STATE_SUBDIR, f"{self.feed}.json")

    def load(self, now):
        for p in (self.path, self.path + ".tmp"):  # .tmp only matters after a mid-replace crash
            try:
                with open(p, encoding="utf-8") as f:
                    self.entries, self.source = json.load(f), "state file"
                return self
            except (OSError, ValueError):
                pass
        return self.rebuild(now)

    def rebuild(self, now):
        """Replay the landing files of the last keep_days; the last version of each key wins."""
        since = now - dt.timedelta(days=self.keep_days)
        self.entries = {}
        for rec in iter_landing_records(self.root, self.feed, since):
            core = core_record(rec)
            if core.get("time_tag"):
                self.entries[rec_key(core, self.key_fields)] = [rec_hash(core), core["time_tag"]]
        self.source = "rebuilt from landing files"
        return self

    def select_changed(self, records):
        """Records whose key is new or whose content differs from the last landed version.
        Updates the state; a key repeated within one payload is landed once."""
        out, new, revised = [], 0, 0
        for rec in records:
            if not rec.get("time_tag"):
                continue
            k, h = rec_key(rec, self.key_fields), rec_hash(rec)
            prev = self.entries.get(k)
            if prev is not None and prev[0] == h:
                continue
            if prev is None:
                new += 1
            else:
                revised += 1
            self.entries[k] = [h, rec["time_tag"]]
            out.append(rec)
        return out, new, revised

    def save(self, now):
        """Prune entries older than keep_days (unparseable time tags are kept), write atomically."""
        cutoff = now - dt.timedelta(days=self.keep_days)
        kept = {}
        for k, v in self.entries.items():
            t = parse_tag(v[1])
            if t is None or t >= cutoff:
                kept[k] = v
        self.entries = kept
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(kept, f, separators=(",", ":"))
        try:
            os.replace(tmp, self.path)
        except OSError:  # in case the volume mount refuses an overwriting rename
            shutil.copyfile(tmp, self.path)
            os.remove(tmp)
        return self


# ---------------------------------------------------------------------------- output files
def write_landing(root, feed, records, fetched_at):
    folder = os.path.join(root, feed)
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/{feed}_{stamp(fetched_at)}{LANDING_EXT}"
    fetched_iso = iso(fetched_at)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            out = dict(rec)
            out["feed"] = feed
            out["fetched_at"] = fetched_iso
            f.write(json.dumps(out, separators=(",", ":")) + "\n")
    return path


def write_fetch_log(root, rows, run_at):
    folder = os.path.join(root, LOG_SUBDIR)
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/fetch_log_{stamp(run_at)}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return path


# ---------------------------------------------------------------------------- one fetch run
def run_fetch(root, get_json, now_fn=utc_now, feeds=FEEDS):
    """Fetch every feed with get_json(url) -> payload (a list of records, or what the feed's
    `parse` turns into one), land what changed, log the run.
    Raises RuntimeError after writing everything if any feed failed (so job alerts fire)."""
    run_at = now_fn()
    log, failures = [], []
    for feed, cfg in feeds.items():
        fetched_at = now_fn()
        row = {"feed": feed, "fetched_at": iso(fetched_at), "status": "ok",
               "n_fetched": None, "n_new": None, "n_revised": None, "n_skipped": None,
               "newest_time_tag": None, "newest_lag_min": None,
               "landing_file": None, "state_source": None, "error": None}
        try:
            payload = get_json(feed_url(cfg, fetched_at))
            records = cfg["parse"](payload) if "parse" in cfg else payload
            state = FeedState(root, feed, cfg["key"],
                              cfg.get("keep_days", KEEP_STATE_DAYS)).load(fetched_at)
            changed, new, revised = state.select_changed(records)
            path = write_landing(root, feed, changed, fetched_at) if changed else None
            state.save(fetched_at)  # immediately after the landing file
            tags = [t for t in (parse_tag(r.get("time_tag")) for r in records) if t is not None]
            newest = max(tags) if tags else None
            row.update(
                n_fetched=len(records), n_new=new, n_revised=revised,
                n_skipped=len(records) - len(changed),
                newest_time_tag=iso(newest) if newest else None,
                newest_lag_min=round((fetched_at - newest).total_seconds() / 60, 1) if newest else None,
                landing_file=path, state_source=state.source,
            )
            print(f"{feed}: {len(records)} fetched, {new} new, {revised} revised, "
                  f"{row['n_skipped']} skipped -> {path or '(nothing new, no file)'} "
                  f"(newest record {row['newest_lag_min']} min old; state: {state.source})")
        except Exception as e:
            row.update(status="failed", error=str(e)[:1000])
            failures.append(feed)
            print(f"FAILED {feed}: {e}")
        log.append(row)
    write_fetch_log(root, log, run_at)
    if failures:
        raise RuntimeError(f"feeds failed this run: {failures}")
    return log
