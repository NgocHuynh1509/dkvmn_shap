"""
Chuyen original_train.csv / original_test.csv (4 dong moi hoc sinh:
so luong, cau hoi, ky nang, dap an) sang dinh dang pykt.

Dung:
    python convert_xes_to_pykt.py --train original_train.csv --test original_test.csv --out ../data/xes3g5m
"""
import argparse
import csv
import os
import random

MAXLEN = 200
MIN_SEQ_LEN = 3
N_FOLDS = 5


def read_students(path):
    with open(path, encoding="utf-8-sig") as f:
        lines = [l.strip().strip(",") for l in f if l.strip()]
    students = []
    for i in range(0, len(lines) - 3, 4):
        n = int(float(lines[i]))
        qs = [int(x) for x in lines[i + 1].split(",") if x != ""]
        cs = [x.split("_")[0] for x in lines[i + 2].split(",") if x != ""]  # nhieu KC -> lay KC dau
        cs = [int(x) for x in cs]
        rs = [int(x) for x in lines[i + 3].split(",") if x != ""]
        L = min(n, len(qs), len(cs), len(rs))
        if L < MIN_SEQ_LEN:
            continue
        students.append((qs[:L], cs[:L], rs[:L]))
    return students


def pad(seq, fill=-1):
    return seq + [fill] * (MAXLEN - len(seq))


def to_rows(uid, q, c, r):
    """Cat chuoi thanh cac doan MAXLEN, dem -1."""
    rows = []
    for s in range(0, len(q), MAXLEN):
        qq, cc, rr = q[s:s + MAXLEN], c[s:s + MAXLEN], r[s:s + MAXLEN]
        if len(qq) < MIN_SEQ_LEN:
            continue
        sel = [1] * len(qq)
        join = lambda a: ",".join(str(x) for x in pad(a))
        rows.append([str(uid), join(qq), join(cc), join(rr), "NA", "NA", join(sel), join([0] * len(qq))])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    train = read_students(args.train)
    test = read_students(args.test)
    max_q = max(max(s[0]) for s in train + test)
    max_c = max(max(s[1]) for s in train + test)

    random.Random(args.seed).shuffle(train)
    head = ["uid", "questions", "concepts", "responses", "timestamps", "usetimes", "selectmasks", "is_repeat"]
    with open(os.path.join(args.out, "train_valid_sequences.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold"] + head)
        for i, (q, c, r) in enumerate(train):
            for row in to_rows(i, q, c, r):
                w.writerow([i % N_FOLDS] + row)
    with open(os.path.join(args.out, "test_sequences.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fold"] + head)
        for i, (q, c, r) in enumerate(test):
            for row in to_rows(i, q, c, r):
                w.writerow([-1] + row)

    print(f"hoc sinh train: {len(train)}, test: {len(test)}")
    print(f"max question id: {max_q}, max concept id: {max_c}")
    print(f'=> data_config: "num_q": {max_q + 1}, "num_c": {max_c + 1}')


if __name__ == "__main__":
    main()