"""
pipeline_ab_test.py — A/B เทียบ accuracy

BASELINE (ของเดิม) : build_dict.extract_features
PIPELINE v2 (ใหม่) : preprocess_v2.extract_features_v2  (select->remove bg->fill->remove glow)

วัดแบบเดียวกับ cross_validate.py (leave-one-dataset-out บน 11 datasets, 210 หมาก)
  classifier = build_dict.match_piece (v1-vector) เหมือนกันทั้งสองฝั่ง
  เพื่อแยกผลของ "feature/preprocess" ออกจาก "classifier"

การใช้งาน:
  python3 pipeline_ab_test.py            # เทียบทั้งสองฝั่ง
  python3 pipeline_ab_test.py base       # เฉพาะ baseline
  python3 pipeline_ab_test.py v2         # เฉพาะ pipeline v2
"""

import sys
from collections import defaultdict, Counter

import cv2
import numpy as np

from build_dict import BASE_DIR, COLS, SIDES, PIECES, match_piece
from dataset_loader import load_gt
from preprocess_v2 import extract_features_v2
from match_v3 import match_piece_v3


DATASET_DIR = BASE_DIR / "dataset_dl"


def get_cell(image: np.ndarray, coord: str) -> np.ndarray:
    H, W = image.shape[:2]
    col = COLS.index(coord[0])
    row = 8 - int(coord[1])
    x1 = int(round(W * col / 8))
    y1 = int(round(H * row / 8))
    x2 = int(round(W * (col + 1) / 8))
    y2 = int(round(H * (row + 1) / 8))
    return image[y1:y2, x1:x2]


def make_empty_dict():
    return {s: {p: [] for p in PIECES} for s in SIDES}


def build_samples(dataset_name, feat_fn):
    gt = load_gt()
    img = cv2.imread(str(DATASET_DIR / dataset_name))
    if img is None:
        raise FileNotFoundError(dataset_name)
    out = []
    for coord, (side, piece) in gt[dataset_name].items():
        cell = get_cell(img, coord)
        feats = feat_fn(cell)
        feats["side"] = side  # ใช้ GT side (แยกผลของ shape ออกจาก side detection)
        out.append({"ds": dataset_name, "coord": coord, "side": side,
                    "piece": piece, "features": feats})
    return out


def train_on(samples):
    d = make_empty_dict()
    for s in samples:
        d[s["side"]][s["piece"]].append(s["features"])
    return d


def run_cv(feat_fn, name, matcher=match_piece, verbose_wrongs=False):
    datasets = list(load_gt().keys())
    all_samples = {ds: build_samples(ds, feat_fn) for ds in datasets}

    total_ok = total = 0
    per_piece = defaultdict(lambda: [0, 0])
    confusion = defaultdict(Counter)
    wrongs = []

    for test_ds in datasets:
        train = [s for ds in datasets if ds != test_ds for s in all_samples[ds]]
        test = all_samples[test_ds]
        d = train_on(train)
        for smp in test:
            pred, _, info = matcher(smp["features"], d)
            gt = smp["piece"]
            ok = pred == gt
            total += 1
            total_ok += ok
            per_piece[gt][1] += 1
            per_piece[gt][0] += ok
            confusion[gt][pred] += 1
            if not ok:
                wrongs.append((test_ds, smp["coord"], smp["side"], gt, pred))

    print("\n" + "=" * 56)
    print(f"[{name}] OVERALL: {total_ok}/{total} = {total_ok / total:.1%}")
    print("--- per piece ---")
    for p in PIECES:
        if per_piece[p][1]:
            ok, t = per_piece[p]
            print(f"  {p:8s}: {ok:3d}/{t:3d} = {ok / t:.0%}")
    if verbose_wrongs:
        print(f"--- wrong ({len(wrongs)}) ---")
        for w in wrongs:
            print(f"  {w[0]} {w[2][0]} {w[1]:4s} gt={w[3]:8s} pred={w[4]}")
    return total_ok, total, per_piece


def _summarize_wrongs():
    """คืน list ของ (gt,pred) ที่ผิด สำหรับวิเคราะห์"""
    return None


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"

    from build_dict import extract_features

    results = {}
    if which in ("both", "base", "all"):
        results["baseline"] = run_cv(extract_features, "BASELINE (extract_features)")
    if which in ("both", "v2", "all"):
        results["v2"] = run_cv(extract_features_v2, "PIPELINE v2 (clean+fill+remove glow)")
    if which in ("both", "v3", "all"):
        results["v2+v3"] = run_cv(extract_features_v2, "PIPELINE v2 + v3 post-rule (ring_minima)",
                                   matcher=match_piece_v3)
    if which in ("v3only", "all"):
        results["v1+v3"] = run_cv(extract_features, "BASELINE + v3 post-rule",
                                   matcher=match_piece_v3)

    if len(results) >= 2:
        print("\n" + "#" * 56)
        print("# เปรียบเทียบ")
        print("#" * 56)
        ref = list(results.keys())[0]
        ref_per = results[ref][2]
        for k, (ok, tot, per) in results.items():
            print(f"  {k:10s}: {ok:3d}/{tot} = {ok / tot:.1%}")
        print(f"--- per piece (ref = {ref}) ---")
        target = list(results.keys())[-1]
        tper = results[target][2]
        for p in PIECES:
            if ref_per[p][1]:
                print(f"  {p:8s}: {ref_per[p][0]:2d}/{ref_per[p][1]:2d} -> {tper[p][0]:2d}/{tper[p][1]:2d}")

