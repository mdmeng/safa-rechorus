#!/usr/bin/env python3.10
# -*- coding: utf-8 -*-
"""ReChorus ML_1MTOPK prep, faithful to ReChorus/data/MovieLens_1M/MovieLens-1M.ipynb.
Run:  python3.10 prep_ml1m.py [--skip-neg]    # 数据根目录取环境变量 SAFA_BASE（默认 ~/safa-rec）
Only deliberate deviation from the notebook: train.csv is sorted by `time` ascending
(required by ReChorus/data/README.md for sequential models) and `time` is written as int
(matches data/Grocery_and_Gourmet_Food/train.csv)."""
import json
import os
import sys
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

BASE = __import__("os").environ.get("SAFA_BASE", __import__("os").path.expanduser("~/safa-rec"))
DATASET = "ml-1m"
RAW_DIR = os.path.join(BASE, "raw")
RAW_PATH = os.path.join(RAW_DIR, DATASET)          # holds ratings.dat / movies.dat
ZIP = os.path.join(RAW_DIR, DATASET + ".zip")
OUT = os.path.join(BASE, "ReChorus/data/ML_1MTOPK")
URL = "http://files.grouplens.org/datasets/movielens/ml-1m.zip"
NEG_ITEMS = 99


def log(m):
    print(m, flush=True)


def download_unzip():
    if not os.path.isfile(ZIP):
        os.makedirs(RAW_DIR, exist_ok=True)
        log("downloading %s (curl -k -L -o %s)" % (URL, ZIP))
        rc = os.system('curl -k -sS -L --max-time 600 -o %s %s' % (ZIP, URL))
        if rc != 0 or os.path.getsize(ZIP) < 5_000_000:
            raise SystemExit("DOWNLOAD FAILED rc=%s size=%s" %
                             (rc, os.path.getsize(ZIP) if os.path.exists(ZIP) else -1))
    if not os.path.isfile(os.path.join(RAW_PATH, "ratings.dat")):
        log("unzipping -> %s" % RAW_PATH)
        with zipfile.ZipFile(ZIP) as f:
            for name in f.namelist():
                log("Extract %s" % name)
                f.extract(name, RAW_DIR)


def read_ratings():
    """Notebook cell 'read interaction data': sep '::', rating>=4 -> label=1."""
    interactions, user_freq, item_freq = [], {}, {}
    with open(os.path.join(RAW_PATH, "ratings.dat")) as F:
        for line in F:
            p = line.strip().split("::")
            if len(p) != 4:
                continue
            uid, iid, rating, time = p[0], p[1], float(p[2]), float(p[3])
            label = 1 if rating >= 4 else 0
            interactions.append([uid, time, iid, label])
            if int(label) == 1:
                user_freq[uid] = user_freq.get(uid, 0) + 1
                item_freq[iid] = item_freq.get(iid, 0) + 1
    log("raw rows=%d pos=%d users=%d items=%d" %
        (len(interactions), sum(len(v) for v in [user_freq]), len(user_freq), len(item_freq)))
    return interactions, user_freq, item_freq


def five_core(interactions, user_freq, item_freq):
    """Notebook cell '5-core filtering' (counts are over positive interactions only)."""
    select_uid, select_iid = [], []
    while len(select_uid) < len(user_freq) or len(select_iid) < len(item_freq):
        select_uid = [u for u in user_freq if user_freq[u] >= 5]
        select_iid = [i for i in item_freq if item_freq[i] >= 5]
        log("User: %d/%d, Item: %d/%d" %
            (len(select_uid), len(user_freq), len(select_iid), len(item_freq)))
        select_uid, select_iid = set(select_uid), set(select_iid)
        user_freq, item_freq = {}, {}
        kept = []
        for line in interactions:
            uid, iid, label = line[0], line[2], line[-1]
            if uid in select_uid and iid in select_iid:
                kept.append(line)
                if int(label) == 1:
                    user_freq[uid] = user_freq.get(uid, 0) + 1
                    item_freq[iid] = item_freq.get(iid, 0) + 1
        interactions = kept
    log("Selected Interactions: %d, Users: %d, Items: %d" %
        (len(interactions), len(select_uid), len(select_iid)))
    return interactions


def get_time_range(hour):
    # notebook get_time_range, Britannica parts-of-the-day
    if hour >= 5 and hour <= 8:
        return 0
    if hour > 8 and hour < 11:
        return 1
    if hour >= 11 and hour <= 12:
        return 2
    if hour > 12 and hour <= 15:
        return 3
    if hour > 15 and hour <= 17:
        return 4
    if hour >= 18 and hour <= 19:
        return 5
    if hour > 19 and hour <= 21:
        return 6
    if hour > 21:
        return 7
    return 8  # 0-4 am


def build_df(interactions):
    df = pd.DataFrame(interactions, columns=["user_id", "time", "news_id", "label"])
    df["timestamp"] = [datetime.fromtimestamp(t) for t in df["time"].values]
    df["hour"] = df["timestamp"].apply(lambda x: x.hour)
    df["weekday"] = df["timestamp"].apply(lambda x: x.weekday())
    df["date"] = df["timestamp"].apply(lambda x: x.date())
    df["period"] = df.hour.apply(lambda x: get_time_range(x))
    min_date = df.date.min()
    df["day"] = (df.date - min_date).apply(lambda x: x.days)
    log("TZ=%s  day range=[%d,%d]  n=%d" %
        (time.tzname if False else datetime.now().astimezone().tzname(),
         df.day.min(), df.day.max(), len(df)))
    return df


def generate_negative(data_df, all_items, clicked_item_set, random_seed, neg_item_num=99):
    """Identical RNG consumption order as the notebook version; the only change is that the
    per-row 'already sampled' set is maintained incrementally instead of being rebuilt with
    set(neg_items[i][:j]) on every j (same membership, O(99) instead of O(99^2))."""
    np.random.seed(random_seed)
    neg_items = np.random.choice(all_items, (len(data_df), neg_item_num))
    for i, uid in enumerate(data_df["user_id"].values):
        clicked = clicked_item_set[uid]
        seen = set()
        for j in range(neg_item_num):
            v = int(neg_items[i][j])
            while v in clicked or v in seen:
                v = int(np.random.choice(all_items, 1)[0])   # [0] 取标量，避免 ndarray
                neg_items[i][j] = v
            seen.add(v)
    return neg_items.tolist()


def main():
    download_unzip()
    interactions, uf, itf = read_ratings()
    interactions = five_core(interactions, uf, itf)
    interaction_df = build_df(interactions)

    pos = interaction_df.loc[interaction_df.label == 1].copy()
    pos.rename(columns={"hour": "c_hour_c", "weekday": "c_weekday_c", "period": "c_period_c",
                        "day": "c_day_f", "user_id": "original_user_id"}, inplace=True)

    max_day = pos.c_day_f.max()
    s1, s2 = int(max_day * 0.8), int(max_day * 0.9)
    log("max_day=%d split1=%d split2=%d" % (max_day, s1, s2))
    train = pos.loc[pos.c_day_f <= s1].copy()
    val_test = pos.loc[pos.c_day_f > s1].copy()
    val_test.sort_values(by="time", inplace=True)
    val = val_test.loc[val_test.c_day_f <= s2].copy()
    test = val_test.loc[val_test.c_day_f > s2].copy()
    tu, ti = set(train.original_user_id.unique()), set(train.news_id.unique())
    val_sel = val.loc[val.original_user_id.isin(tu) & val.news_id.isin(ti)].copy()
    test_sel = test.loc[test.original_user_id.isin(tu) & test.news_id.isin(ti)].copy()
    log("Train user: %d, item: %d" % (len(tu), len(ti)))
    log("Validation user: %d, item: %d" % (val_sel.original_user_id.nunique(), val_sel.news_id.nunique()))
    log("Test user: %d, item: %d" % (test_sel.original_user_id.nunique(), test_sel.news_id.nunique()))

    all_df = pd.concat([train, val_sel, test_sel], axis=0)
    # notebook: keys are the raw string ids from ratings.dat -> sorted lexicographically
    u2n = dict(zip(sorted(all_df.original_user_id.unique()),
                   range(1, all_df.original_user_id.nunique() + 1)))
    i2n = dict(zip(sorted(all_df.news_id.unique()), range(1, all_df.news_id.nunique() + 1)))
    for d in (train, val_sel, test_sel):
        d["user_id"] = d.original_user_id.apply(lambda x: u2n[x])
        d["item_id"] = d["news_id"].apply(lambda x: i2n[x])
    all_df["user_id"] = all_df.original_user_id.apply(lambda x: u2n[x])
    all_df["item_id"] = all_df["news_id"].apply(lambda x: i2n[x])

    os.makedirs(OUT, exist_ok=True)
    json.dump({int(k): v for k, v in u2n.items()}, open(os.path.join(OUT, "user2newid.json"), "w"))
    json.dump({int(k): v for k, v in i2n.items()}, open(os.path.join(OUT, "item2newid.json"), "w"))

    clicked = {u: set(g["item_id"].values.tolist()) for u, g in all_df.groupby("user_id")}
    all_items = all_df.item_id.unique()
    val_sel["neg_items"] = generate_negative(val_sel, all_items, clicked, 1, NEG_ITEMS)
    test_sel["neg_items"] = generate_negative(test_sel, all_items, clicked, 2, NEG_ITEMS)

    cols = ["user_id", "item_id", "time", "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f"]
    train = train.sort_values(by="time", kind="mergesort").reset_index(drop=True)
    for d, name, nc in ((train, "train.csv", cols), (val_sel, "dev.csv", cols + ["neg_items"]),
                        (test_sel, "test.csv", cols + ["neg_items"])):
        o = d[nc].copy()
        o["time"] = o["time"].astype("int64")
        o.to_csv(os.path.join(OUT, name), sep="\t", index=False)
        log("wrote %s rows=%d" % (name, len(o)))

    meta = pd.read_csv(os.path.join(RAW_PATH, "movies.dat"), sep="::",
                       names=["movieId", "title", "genres"], encoding="latin-1", engine="python")
    # movies.dat 的 movieId 是 int，而 ratings.dat 手工解析出的 news_id 是 str，
    # 必须统一成 str 否则 isin 全部匹配不上（原 notebook 在此处会产出 0 行）
    meta["movieId"] = meta["movieId"].astype(str)
    sel = meta.loc[meta.movieId.isin(set(str(x) for x in all_df.news_id.unique()))].copy()
    sel["item_id"] = sel.movieId.apply(lambda x: i2n[x])
    g2i = dict(zip(sorted(sel.genres.unique()), range(1, sel.genres.nunique() + 1)))
    sel["i_genre_c"] = sel.genres.apply(lambda x: g2i[x])
    t2i = dict(zip(sorted(sel.title.unique()), range(1, sel.title.nunique() + 1)))
    sel["i_title_c"] = sel.title.apply(lambda x: t2i[x])
    sel[["item_id", "i_genre_c", "i_title_c"]].to_csv(
        os.path.join(OUT, "item_meta.csv"), sep="\t", index=False)
    log("wrote item_meta.csv rows=%d genres=%d titles=%d" % (len(sel), len(g2i), len(t2i)))


if __name__ == "__main__":
    main()
