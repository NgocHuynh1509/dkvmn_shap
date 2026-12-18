"""
Chuyen ASSISTments 2009 (skill-builder, file goc dang 1 dong = 1 lan lam bai) sang dinh dang
pykt cua repo dkvmn_shap (1 dong = 1 doan chuoi toi da 200 buoc cua 1 hoc sinh).

Dung (chay o thu muc goc repo):
    python convert_assist2009_to_pykt.py --csv skill_builder_data.csv --out ../data/assist2009 \
        --update_config configs/data_config.json

Cot can co trong CSV: order_id, user_id, problem_id, skill_id, correct  (co them 'original' thi loc luon).

Quy uoc:
  - question = problem_id, concept = skill_id, response = correct (0/1); ID duoc danh lai 0..n-1.
  - Bo dong thieu skill_id / problem_id / correct; bo correct khac 0/1.
  - Mac dinh chi giu bai goc (original == 1), bo cac cau scaffolding. Dung --keep_scaffold 1 de giu.
  - Mot lan lam bai co nhieu skill (trung order_id) -> giu skill dau tien (repo chi dung 1 concept / cau).
  - Sap xep theo order_id; hoc sinh < MIN_SEQ_LEN buoc bi bo; chuoi dai cat thanh doan MAXLEN, doan cuoi
    ngan hon MIN_SEQ_LEN bi bo (giong convert_xes_to_pykt.py).
  - Chia theo HOC SINH: test_ratio hoc sinh lam test (fold = -1), phan con lai chia 5 fold.
"""
import argparse
import csv
import json
import os
import random

import pandas as pd

MAXLEN = 200
MIN_SEQ_LEN = 3
N_FOLDS = 5
HEAD = ["uid", "questions", "concepts", "responses", "timestamps", "usetimes", "selectmasks", "is_repeat"]


def read_csv_any(path):
    for enc in ("utf-8-sig", "ISO-8859-1"):  # file ASSISTments 2009 goc thuong la latin-1
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise RuntimeError("Khong doc duoc file CSV (thu utf-8 va latin-1 deu loi)")


def load_interactions(path, keep_scaffold):
    df = read_csv_any(path)
    need = ["order_id", "user_id", "problem_id", "skill_id", "correct"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise SystemExit(f"CSV thieu cot: {miss}. Cac cot hien co: {list(df.columns)}")
    n0 = len(df)
    df = df.dropna(subset=need)
    df = df[df["correct"].isin([0, 1])]
    if "original" in df.columns and not keep_scaffold:
        df = df[df["original"] == 1]
    df = df.sort_values("order_id", kind="stable").drop_duplicates(subset=["order_id"], keep="first")
    print(f"dong goc: {n0}, sau khi loc: {len(df)}")

    # danh lai ID lien tuc tu 0 (so nho -> lon de ket qua on dinh)
    skills = sorted(df["skill_id"].astype(float).astype(int).unique())
    probs = sorted(df["problem_id"].astype(float).astype(int).unique())
    c_map = {v: i for i, v in enumerate(skills)}
    q_map = {v: i for i, v in enumerate(probs)}
    df = df.assign(
        c=df["skill_id"].astype(float).astype(int).map(c_map),
        q=df["problem_id"].astype(float).astype(int).map(q_map),
        r=df["correct"].astype(int),
    )
    return df, len(probs), len(skills)


def to_students(df):
    students = []
    for uid, g in df.groupby("user_id", sort=True):  # g da sap theo order_id
        if len(g) < MIN_SEQ_LEN:
            continue
        students.append((int(uid), g["q"].tolist(), g["c"].tolist(), g["r"].tolist()))
    return students


def pad(seq, fill=-1):
    return seq + [fill] * (MAXLEN - len(seq))


def to_rows(uid, q, c, r):
    rows = []
    for s in range(0, len(q), MAXLEN):
        qq, cc, rr = q[s:s + MAXLEN], c[s:s + MAXLEN], r[s:s + MAXLEN]
        if len(qq) < MIN_SEQ_LEN:
            continue
        join = lambda a: ",".join(str(x) for x in pad(a))
        rows.append([str(uid), join(qq), join(cc), join(rr), "NA", "NA", join([1] * len(qq)), join([0] * len(qq))])
    return rows


def write_split(path, students, fold_of):
    n = 0
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold"] + HEAD)
        for i, (uid, q, c, r) in enumerate(students):
            for row in to_rows(uid, q, c, r):
                w.writerow([fold_of(i)] + row)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="file ASSISTments 2009 skill-builder goc")
    ap.add_argument("--out", required=True, help="thu muc xuat, vd ../data/assist2009")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--keep_scaffold", type=int, default=0, help="1 = giu ca cau scaffolding (original = 0)")
    ap.add_argument("--update_config", default="", help="duong dan data_config.json de tu them muc assist2009")
    ap.add_argument("--dpath", default="../data/assist2009", help="gia tri dpath ghi vao data_config")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df, num_q, num_c = load_interactions(args.csv, bool(args.keep_scaffold))
    students = to_students(df)
    random.Random(args.seed).shuffle(students)
    n_test = int(len(students) * args.test_ratio)
    test, train = students[:n_test], students[n_test:]

    n_tr = write_split(os.path.join(args.out, "train_valid_sequences.csv"), train, lambda i: i % N_FOLDS)
    n_te = write_split(os.path.join(args.out, "test_sequences.csv"), test, lambda i: -1)

    print(f"hoc sinh: {len(students)} (train/valid {len(train)}, test {len(test)}); "
          f"so doan chuoi: {n_tr} + {n_te}; tong luot lam bai: {len(df)}")
    print(f"num_q = {num_q}, num_c = {num_c}")

    entry = {
        "dpath": args.dpath, "num_q": num_q, "num_c": num_c,
        "input_type": ["questions", "concepts"], "max_concepts": 1,
        "min_seq_len": MIN_SEQ_LEN, "maxlen": MAXLEN, "emb_path": "",
        "train_valid_original_file": "train_valid.csv", "train_valid_file": "train_valid_sequences.csv",
        "folds": list(range(N_FOLDS)),
        "test_original_file": "test.csv", "test_file": "test_sequences.csv",
        "test_window_file": "test_window_sequences.csv",
    }
    if args.update_config:
        with open(args.update_config, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["assist2009"] = entry
        with open(args.update_config, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=4)
        print(f"da them muc 'assist2009' vao {args.update_config}")
    else:
        print('Them vao configs/data_config.json:\n"assist2009": ' + json.dumps(entry, indent=4))


if __name__ == "__main__":
    main()
