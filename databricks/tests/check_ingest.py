#!/usr/bin/env python3
"""
Local checks for the ingest code (databricks/ingest/landing.py). Run after any change to it,
from the project root:
  .venv/bin/python databricks/tests/check_ingest.py

1. State rebuild reads .json and .jsonl landing files in stamp order (on the exported landing
   files in data/live_raw/).
2. Unit tests of FeedState: new/revised/repeat, in-payload duplicates, pruning, corrupt state,
   crash between landing and state file.
3. models/kp_live.read_landing reads what write_landing writes.
4. The GFZ Hp30 feed: payload parsing, request URL, revisions and the 45-day state retention
   (uses data/raw/gfz_Hp30_2026.json from notebook 00).
"""

import copy
import datetime as dt
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "databricks" / "ingest"))
sys.path.insert(0, str(ROOT / "databricks" / "models"))

import landing  # noqa: E402

LIVE_RAW = ROOT / "data" / "live_raw"
UTC = dt.timezone.utc


# ---------------------------------------------------------------------------- 1. rebuild
def check_mixed_extensions():
    """Folders holding the deployment's .json files plus .jsonl files (first consolidated run):
    the rebuild must read both, in stamp order, and equal the rebuild of an all-.json copy."""
    with tempfile.TemporaryDirectory() as tmp:
        mixed, plain = Path(tmp) / "mixed", Path(tmp) / "plain"
        for feed in landing.SWPC_FEEDS:
            files = sorted((LIVE_RAW / feed).glob(f"{feed}_*.json"))
            (mixed / feed).mkdir(parents=True)
            (plain / feed).mkdir(parents=True)
            for i, f in enumerate(files):  # alternate extensions so order matters
                ext = ".jsonl" if i % 2 else ".json"
                shutil.copyfile(f, mixed / feed / (f.stem + ext))
                shutil.copyfile(f, plain / feed / f.name)
            now = landing.file_stamp(files[-1].name, feed)
            key = landing.FEEDS[feed]["key"]
            a = landing.FeedState(str(mixed), feed, key).rebuild(now).entries
            b = landing.FeedState(str(plain), feed, key).rebuild(now).entries
            assert a == b and len(a) > 0, feed
        # new files are written as .json
        p = landing.write_landing(str(mixed), "rtsw_mag", [{"time_tag": "2026-11-21T12:00:00"}], now)
        assert p.endswith(".json") and landing.file_stamp(Path(p).name, "rtsw_mag") is not None
    print("ok  rebuild reads .json and .jsonl landing files in stamp order; new files are .json")


# ---------------------------------------------------------------------------- 3. unit tests
def check_feed_state():
    now = dt.datetime(2026, 11, 21, 12, 0, tzinfo=UTC)
    key = ("source", "time_tag")
    a = {"source": "SOLAR1", "time_tag": "2026-11-21T11:00:00", "bt": 5.0}
    b = {"source": "SOLAR1", "time_tag": "2026-11-21T11:01:00", "bt": 6.0}
    with tempfile.TemporaryDirectory() as root:
        st = landing.FeedState(root, "rtsw_mag", key).load(now)
        assert st.source == "rebuilt from landing files" and st.entries == {}

        out, new, rev = st.select_changed([a, dict(a), b, {"source": "X"}])
        assert (len(out), new, rev) == (2, 2, 0), "in-payload duplicate or missing time_tag mishandled"
        out, new, rev = st.select_changed([a, b])
        assert (len(out), new, rev) == (0, 0, 0), "repeats must be skipped"
        out, new, rev = st.select_changed([dict(a, bt=5.5), b])
        assert (len(out), new, rev) == (1, 0, 1), "revision not detected"

        old = {"source": "SOLAR1", "time_tag": "2026-11-10T00:00:00", "bt": 1.0}
        st.select_changed([old])
        st.entries["weird"] = ["h", "not-a-time"]
        st.save(now)
        saved = json.loads(Path(st.path).read_text())
        assert landing.rec_key(old, key) not in saved and "weird" in saved, "pruning wrong"
        assert landing.FeedState(root, "rtsw_mag", key).load(now).entries == saved

        Path(st.path).write_text("{corrupt")
        st2 = landing.FeedState(root, "rtsw_mag", key).load(now)
        assert st2.source == "rebuilt from landing files"

        # crash after the landing file but before the state file: a stale state file re-lands
        # the records once; a missing state file is rebuilt from landing files (no re-landing)
        st3 = landing.FeedState(root, "rtsw_mag", key).load(now)
        st3.save(now)                                           # state without c
        c = {"source": "SOLAR1", "time_tag": "2026-11-21T11:02:00", "bt": 7.0}
        st3.select_changed([c])
        landing.write_landing(root, "rtsw_mag", [c], now)       # ...crash before save
        relanded, _, _ = landing.FeedState(root, "rtsw_mag", key).load(now).select_changed([c])
        Path(st.path).unlink()
        rebuilt, _, _ = landing.FeedState(root, "rtsw_mag", key).load(now).select_changed([c])
        assert len(relanded) == 1 and len(rebuilt) == 0
    print("ok  FeedState: new/revised/repeat, in-payload duplicates, pruning, corrupt state, "
          "crash between landing and state file")


# ---------------------------------------------------------------------------- 4. reader compat
def check_kp_live_reader():
    import kp_live
    now = dt.datetime(2026, 11, 21, 12, 5, 30, tzinfo=UTC)
    recs = [{"source": "SOLAR1", "time_tag": "2026-11-21T12:00:00", "active": True, "bt": 5.0}]
    with tempfile.TemporaryDirectory() as root:
        landing.write_landing(root, "rtsw_mag", recs, now)
        df = kp_live.read_landing(root, "rtsw_mag")
    assert len(df) == 1 and df.loc[0, "fetched_at"] == "2026-11-21T12:05:30Z"
    assert df.loc[0, "feed"] == "rtsw_mag" and df.loc[0, "bt"] == 5.0
    print("ok  models/kp_live.read_landing reads files written by landing.write_landing")


# ---------------------------------------------------------------------------- 5. hp30 feed
def check_hp30_feed():
    gfz = json.loads((ROOT / "data" / "raw" / "gfz_Hp30_2026.json").read_text())
    tail = {"datetime": gfz["datetime"][-200:], "Hp30": gfz["Hp30"][-200:], "meta": gfz["meta"]}
    recs = landing.parse_hp30(tail)
    assert len(recs) == 200 and recs[-1] == {"time_tag": gfz["datetime"][-1], "hp30": gfz["Hp30"][-1]}
    gaps = landing.parse_hp30({"datetime": ["a", "b", "c"], "Hp30": [1.0, None, -1]})
    assert gaps == [{"time_tag": "a", "hp30": 1.0}], "unpublished values must be skipped"
    for bad in ([1, 2], {"Hp30": []}, {"datetime": ["a"], "Hp30": []}):
        try:
            landing.parse_hp30(bad)
            raise AssertionError(f"accepted bad payload {bad}")
        except ValueError:
            pass

    now = dt.datetime(2026, 11, 22, 3, 5, 9, tzinfo=UTC)
    url = landing.hp30_url(now)
    assert url == ("https://kp.gfz.de/app/json/?start=2026-10-13T00:00:00Z"
                   "&end=2026-11-22T03:05:09Z&index=Hp30"), url

    # three runs on a 40-day payload: all new; nothing; one revised + one new interval.
    # The 30-day-old intervals must stay in the state (45-day retention), not re-land.
    tags = [landing.iso(now.replace(minute=0, second=0) - dt.timedelta(minutes=30 * i))
            for i in range(40 * 48, 0, -1)]
    base = {"datetime": tags, "Hp30": [round(1 + (i % 7) / 3, 3) for i in range(len(tags))]}
    later = copy.deepcopy(base)
    later["Hp30"][100] += 1.0                       # GFZ settles an old value
    later["datetime"].append(landing.iso(now.replace(minute=30, second=0)))
    later["Hp30"].append(2.0)
    feeds = {"hp30": landing.FEEDS["hp30"]}
    with tempfile.TemporaryDirectory() as root:
        for i, payload in enumerate([base, base, later]):
            t = now + dt.timedelta(minutes=15 * i)
            log = landing.run_fetch(root, lambda url, p=payload: copy.deepcopy(p),
                                    now_fn=lambda t=t: t, feeds=feeds)[0]
            expect = [(len(tags), 0), (0, 0), (1, 1)][i]
            assert (log["n_new"], log["n_revised"]) == expect, (i, log)
        state = json.loads((Path(root) / "_state" / "hp30.json").read_text())
        assert len(state) == len(tags) + 1, "intervals pruned from the state"
        rebuilt = landing.FeedState(root, "hp30", ("time_tag",), landing.HP30_KEEP_DAYS).rebuild(t)
        assert rebuilt.entries == state, "rebuild from landing files differs from the state"
        rec = json.loads(open(log["landing_file"]).readline())
        assert set(rec) == {"time_tag", "hp30", "feed", "fetched_at"}
    print(f"ok  hp30 feed: GFZ payload parsing, request URL, {len(tags):,} intervals landed once, "
          f"revision detected, {landing.HP30_KEEP_DAYS}-day state kept and rebuildable")


if __name__ == "__main__":
    check_mixed_extensions()
    check_feed_state()
    check_kp_live_reader()
    check_hp30_feed()
