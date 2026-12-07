"""
Leave-one-dataset-out cross-validation บน 11 datasets (210 pieces)
train 10 -> test 1 (rotate 11 รอบ)
เปรียบเทียบ match_piece (v1-vector) vs match_piece_v2 (rule-based)
"""
import sys
from collections import defaultdict, Counter

from build_dict import match_piece, SIDES, PIECES
from dataset_loader import load_gt, build_samples
from match_v2 import match_piece_v2


def empty_dict():
    return {s: {p: [] for p in PIECES} for s in SIDES}


def train_on(samples):
    d = empty_dict()
    for smp in samples:
        d[smp["side"]][smp["piece"]].append(smp["features"])
    return d


def predict_v1(features, d):
    pred, _, dist = match_piece(features, d)
    return pred, f"dist={dist:.2f}"


def predict_v2(features, d):
    pred, _, method = match_piece_v2(features, d)
    return pred, method


def run_cv(predict_fn, name, verbose=True):
    datasets = list(load_gt().keys())
    all_samples = {ds: build_samples(ds) for ds in datasets}

    total_ok = total = 0
    per_piece = defaultdict(lambda: [0, 0])
    confusion = defaultdict(Counter)
    wrongs = []

    for test_ds in datasets:
        train_samples = [s for ds in datasets if ds != test_ds for s in all_samples[ds]]
        test_samples = all_samples[test_ds]
        d = train_on(train_samples)
        for smp in test_samples:
            pred, info = predict_fn(smp["features"], d)
            gt = smp["piece"]
            ok = pred == gt
            total += 1
            total_ok += ok
            per_piece[gt][1] += 1
            per_piece[gt][0] += ok
            confusion[gt][pred] += 1
            if not ok:
                wrongs.append((test_ds, smp["coord"], smp["side"], gt, pred, info))

    if verbose:
        print(f"--- {name}: wrong predictions ({len(wrongs)}) ---")
        for w in wrongs:
            print(f"  {w[0]} {w[2][0]} {w[1]:4s} gt={w[3]:8s} pred={w[4]:8s} {w[5]}")

    print("\n" + "=" * 50)
    print(f"[{name}] OVERALL: {total_ok}/{total} = {total_ok/total:.1%}")
    print("--- per piece ---")
    for p in PIECES:
        if per_piece[p][1]:
            ok, t = per_piece[p]
            print(f"  {p:8s}: {ok:3d}/{t:3d} = {ok/t:.0%}")
    print("--- confusion (gt -> predicted) ---")
    for gt, cnt in confusion.items():
        print(f"  {gt:8s}: {dict(cnt)}")
    return total_ok, total


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("both", "v1"):
        run_cv(predict_v1, "v1-vector", verbose=False)
    if which in ("both", "v2"):
        run_cv(predict_v2, "v2-rule")
