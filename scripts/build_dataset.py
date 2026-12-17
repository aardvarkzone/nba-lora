#!/usr/bin/env python3
"""Build the NBA play-by-play -> JSON fine-tuning sets.

Source: https://github.com/shufinskiy/nba_data (Apache-2.0), stats.nba.com
play-by-play ("nbastats") regular-season archives. Archives are named by the
season's START year: nbastats_2023 = 2023-24, nbastats_2019 = 2019-20.

Usage:
    python3 build_dataset.py --raw-dir raw --out-dir data            # uses already-downloaded CSVs
    python3 build_dataset.py --raw-dir raw --out-dir data --download # fetch the two archives first

Outputs (chat format, one JSON object per line):
    train.jsonl              ~15,000 rows, 2023-24, games disjoint from test
    test.jsonl               ~500 rows, 2023-24, held-out games
    test_other_season.jsonl  ~500 rows, 2019-20 (out-of-season)
    sample.jsonl             20 rows of train.jsonl, for eyeballing
    stats.json               every count printed below
"""
import argparse
import json
import random
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

import pandas as pd

SEED = 42
TRAIN_SEASON = 2023          # 2023-24
OTHER_SEASON = 2019          # 2019-20
N_TRAIN, N_TEST, N_OTHER, N_SAMPLE = 15_000, 500, 500, 20
N_TEST_GAMES = 40            # held-out 2023-24 games the 500 test rows are drawn from
URL = "https://raw.githubusercontent.com/shufinskiy/nba_data/main/datasets/nbastats_{season}.tar.xz"

SYSTEM_PROMPT = (
    "You convert one NBA play-by-play line into JSON. Reply with only a JSON object with keys "
    "event (made_shot|missed_shot|free_throw_made|free_throw_missed), player (full name), "
    "points (0-3), assist (full name or null), shot_type (3PT|2PT|FT)."
)

SUFFIXES = {"jr.", "jr", "sr.", "sr", "ii", "iii", "iv", "v"}
DIST_RE = re.compile(r"(\d+)'")
AST_RE = re.compile(r"\(([^()]*?) \d+ AST\)")


def download(raw_dir: Path, season: int) -> Path:
    d = raw_dir / f"nbastats_{season}"
    csv = d / f"nbastats_{season}.csv"
    if csv.exists():
        return csv
    d.mkdir(parents=True, exist_ok=True)
    arc = d / f"nbastats_{season}.tar.xz"
    print(f"downloading {URL.format(season=season)}")
    urllib.request.urlretrieve(URL.format(season=season), arc)
    with tarfile.open(arc) as t:
        t.extract(f"nbastats_{season}.csv", d, filter="data")
    return csv


def surname(full: str) -> str:
    """Last name used in the description text, e.g. 'Kelly Oubre Jr.' -> 'oubre'."""
    parts = [p for p in str(full).lower().split() if p not in SUFFIXES]
    return parts[-1] if parts else ""


def label_rows(df: pd.DataFrame, season: int, stats: dict) -> pd.DataFrame:
    """Keep shot / free-throw rows, compute targets, drop rows whose labels disagree."""
    s = stats.setdefault(str(season), {})
    s["raw_rows"] = int(len(df))
    dup = df.duplicated(["GAME_ID", "EVENTNUM"], keep="first")
    s["dropped_duplicate_game_eventnum_rows"] = int(dup.sum())  # the archive repeats some events verbatim
    df = df[~dup].reset_index(drop=True)
    df["_row"] = range(len(df))  # file order = event order (used for score deltas)

    # running total score, carried forward within each game (SCORE is only filled when it changes)
    sc = df["SCORE"].str.extract(r"^\s*(\d+)\s*-\s*(\d+)\s*$").astype(float)
    df["_total"] = sc[0] + sc[1]
    df["_prev_total"] = (df.groupby("GAME_ID")["_total"].transform(lambda x: x.ffill().shift(1))).fillna(0)

    s["games"] = int(df.GAME_ID.nunique())
    shots = df[df.EVENTMSGTYPE.isin([1, 2, 3])].copy()
    s["rows_type_1_2_3"] = int(len(shots))

    home = shots.HOMEDESCRIPTION.fillna("").str.strip()
    away = shots.VISITORDESCRIPTION.fillna("").str.strip()
    one_side = (home != "") ^ (away != "")
    s["dropped_not_exactly_one_description"] = int((~one_side).sum())
    s["dropped_not_exactly_one_description_by_type"] = {
        str(k): int(v) for k, v in shots[~one_side].EVENTMSGTYPE.value_counts().sort_index().items()}
    shots = shots[one_side].copy()
    shots["text"] = (home + away)[one_side]

    no_player = shots.PLAYER1_NAME.isna()
    s["dropped_no_player1"] = int(no_player.sum())
    shots = shots[~no_player].copy()

    t, et = shots.text, shots.EVENTMSGTYPE
    is_miss = t.str.contains(r"\bMISS\b")
    is_3 = t.str.contains(r"\b3PT\b")
    is_ft = t.str.contains("Free Throw")
    has_ast = t.str.contains(r"\d+ AST\)")
    dist = t.str.extract(DIST_RE)[0].astype(float)

    # ---- targets (structured columns first, text only where the columns carry nothing) ----
    shots["event"] = et.map({1: "made_shot", 2: "missed_shot", 3: "free_throw_made"})
    shots.loc[(et == 3) & is_miss, "event"] = "free_throw_missed"
    shots["shot_type"] = "2PT"
    shots.loc[is_3, "shot_type"] = "3PT"
    shots.loc[et == 3, "shot_type"] = "FT"
    pts = pd.Series(0, index=shots.index)
    pts[(et == 1) & is_3] = 3
    pts[(et == 1) & ~is_3] = 2
    pts[(et == 3) & ~is_miss] = 1
    shots["points"] = pts
    shots["assist"] = shots.PLAYER2_NAME.where(et == 1)  # PLAYER2 is the assister only on made FGs

    # ---- consistency checks; each row is dropped for the first check it fails ----
    delta = shots._total - shots._prev_total
    checks = {
        # text vs EVENTMSGTYPE
        "made_fg_text_has_MISS": (et == 1) & is_miss,
        "missed_fg_text_lacks_MISS": (et == 2) & ~is_miss,
        "fg_text_says_free_throw": et.isin([1, 2]) & is_ft,
        "ft_text_lacks_free_throw": (et == 3) & ~is_ft,
        # 3PT token vs shot distance
        "3PT_token_but_distance_lt_22ft": et.isin([1, 2]) & is_3 & (dist < 22),
        "no_3PT_token_but_distance_ge_26ft": et.isin([1, 2]) & ~is_3 & (dist >= 26),
        # points vs SCORE change (only where SCORE is filled: made FG / made FT)
        "made_fg_score_missing": (et == 1) & shots._total.isna(),
        "points_vs_score_change": shots._total.notna() & (delta != shots.points),
        "miss_but_score_filled": shots.points.eq(0) & shots._total.notna(),
        # PLAYER2 vs 'AST' in text
        "assist_text_vs_player2": (et == 1) & (has_ast != shots.PLAYER2_NAME.notna()),
        "player2_on_non_made_fg": (et != 1) & shots.PLAYER2_NAME.notna(),
    }
    # names: PLAYER1 surname must appear in the text; PLAYER2 surname in the "(X n AST)" group
    p1_ok = [surname(n) in tx.lower() for n, tx in zip(shots.PLAYER1_NAME, t)]
    checks["player1_surname_not_in_text"] = ~pd.Series(p1_ok, index=shots.index)
    ast_name = t.str.extract(AST_RE)[0].fillna("")
    p2_ok = [(not isinstance(n, str)) or surname(n) in a.lower() for n, a in zip(shots.assist, ast_name)]
    checks["assister_surname_not_in_AST_text"] = ~pd.Series(p2_ok, index=shots.index)

    # mismatch rates (independent of drop order), for the report
    made = (et == 1).sum()
    s["made_fg_rows"] = int(made)
    s["assist_mismatch_rate_made_fg"] = round(float(checks["assist_text_vs_player2"].sum() / made), 5)
    s["assist_name_mismatch_rate_assisted"] = round(
        float(checks["assister_surname_not_in_AST_text"].sum() / max(1, shots.assist.notna().sum())), 5)
    s["assisted_made_fg_rows"] = int(shots.assist.notna().sum())

    dropped = pd.Series(False, index=shots.index)
    s["dropped_by_check"] = {}
    for name, mask in checks.items():
        new = mask & ~dropped
        s["dropped_by_check"][name] = int(new.sum())
        dropped |= mask
    s["dropped_label_disagreement_total"] = int(dropped.sum())
    shots = shots[~dropped].copy()
    s["kept"] = int(len(shots))
    s["kept_event_counts"] = {k: int(v) for k, v in shots.event.value_counts().items()}
    s["kept_dist_examples_no_distance"] = int(shots.text.str.extract(DIST_RE)[0].isna().sum())
    return shots


def to_example(r, with_meta: bool) -> dict:
    target = {
        "event": r.event,
        "player": r.PLAYER1_NAME,
        "points": int(r.points),
        "assist": r.assist if isinstance(r.assist, str) else None,
        "shot_type": r.shot_type,
    }
    user = f"Period: {int(r.PERIOD)} | Clock: {r.PCTIMESTRING} | {r.text}"
    ex = {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": json.dumps(target)},
    ]}
    if with_meta:
        ex["meta"] = {"game_id": int(r.GAME_ID), "eventnum": int(r.EVENTNUM)}
    return ex


def write_jsonl(path: Path, rows) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    paths = {}
    for season in (TRAIN_SEASON, OTHER_SEASON):
        p = a.raw_dir / f"nbastats_{season}" / f"nbastats_{season}.csv"
        if a.download:
            p = download(a.raw_dir, season)
        if not p.exists():
            sys.exit(f"missing {p}; run with --download")
        paths[season] = p

    stats: dict = {"seed": SEED}
    cur = label_rows(pd.read_csv(paths[TRAIN_SEASON], low_memory=False), TRAIN_SEASON, stats)
    old = label_rows(pd.read_csv(paths[OTHER_SEASON], low_memory=False), OTHER_SEASON, stats)

    # ---- split 2023-24 BY GAME ----
    rng = random.Random(SEED)
    games = sorted(cur.GAME_ID.unique())
    rng.shuffle(games)
    test_games = set(games[:N_TEST_GAMES])
    test_pool = cur[cur.GAME_ID.isin(test_games)]
    train_pool = cur[~cur.GAME_ID.isin(test_games)]
    train = train_pool.sample(n=N_TRAIN, random_state=SEED).sort_values(["GAME_ID", "_row"])
    test = test_pool.sample(n=N_TEST, random_state=SEED).sort_values(["GAME_ID", "_row"])
    other = old.sample(n=N_OTHER, random_state=SEED).sort_values(["GAME_ID", "_row"])
    train = train.sample(frac=1, random_state=SEED)  # shuffle training order
    assert not set(train.GAME_ID) & set(test.GAME_ID)

    train_ex = [to_example(r, False) for r in train.itertuples()]
    write_jsonl(a.out_dir / "train.jsonl", train_ex)
    write_jsonl(a.out_dir / "test.jsonl", [to_example(r, True) for r in test.itertuples()])
    write_jsonl(a.out_dir / "test_other_season.jsonl", [to_example(r, True) for r in other.itertuples()])
    write_jsonl(a.out_dir / "sample.jsonl", train_ex[:N_SAMPLE])

    # how much of each test set could be answered by memorising training names?
    train_names = set(train.PLAYER1_NAME) | set(train.assist.dropna())
    def seen(df):
        return {
            "player_seen_in_train": round(float(df.PLAYER1_NAME.isin(train_names).mean()), 4),
            "assist_seen_in_train_(assisted_rows)": round(float(df.assist.dropna().isin(train_names).mean()), 4),
        }
    stats["split"] = {
        "train_rows": len(train), "train_games": int(train.GAME_ID.nunique()),
        "test_rows": len(test), "test_games": int(test.GAME_ID.nunique()),
        "other_rows": len(other), "other_games": int(other.GAME_ID.nunique()),
        "train_event_counts": {k: int(v) for k, v in train.event.value_counts().items()},
        "test_event_counts": {k: int(v) for k, v in test.event.value_counts().items()},
        "other_event_counts": {k: int(v) for k, v in other.event.value_counts().items()},
        "test_name_overlap": seen(test), "other_name_overlap": seen(other),
    }
    (a.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
