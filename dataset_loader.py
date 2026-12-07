"""
Dataset loader v2 — อ่านจาก dataset_dl/api_response.json (11 datasets, 210 pieces)
- รูป ds{N}.png เป็น crop กระดานแล้ว -> full-image 8x8 crop
- GT จาก labeled_pieces ใน API
"""

import cv2
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

from build_dict import BASE_DIR, COLS, extract_features

DATASET_DIR = BASE_DIR / "dataset_dl"
API_JSON = DATASET_DIR / "api_response.json"


def load_gt() -> dict[str, dict[str, tuple[str, str]]]:
    """คืน { ds_filename: { coord: (side, piece) } } จาก api_response.json"""
    with open(API_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    gt = {}
    for i, ds in enumerate(data["data"]):
        fname = f"ds{i + 1}.png"
        pieces = {}
        for p in ds["labeled_pieces"]:
            pieces[p["coord"]] = (p["side"], p["piece_en"])
        gt[fname] = pieces
    return gt


def get_cell(image: np.ndarray, coord: str) -> np.ndarray:
    H, W = image.shape[:2]
    col = COLS.index(coord[0])
    row = 8 - int(coord[1])
    x1 = int(round(W * col / 8))
    y1 = int(round(H * row / 8))
    x2 = int(round(W * (col + 1) / 8))
    y2 = int(round(H * (row + 1) / 8))
    return image[y1:y2, x1:x2]


def build_samples(dataset_name: str) -> list[dict]:
    gt = load_gt()
    img = cv2.imread(str(DATASET_DIR / dataset_name))
    if img is None:
        raise FileNotFoundError(dataset_name)
    out = []
    for coord, (side, piece) in gt[dataset_name].items():
        cell = get_cell(img, coord)
        feats = extract_features(cell)
        feats["side"] = side
        out.append({"ds": dataset_name, "coord": coord, "side": side, "piece": piece, "features": feats})
    return out


if __name__ == "__main__":
    gt = load_gt()
    total = 0
    type_count = defaultdict(int)
    empty_count = 0
    for fname in gt:
        samples = build_samples(fname)
        total += len(samples)
        for s in samples:
            type_count[s["piece"]] += 1
            if s["features"]["empty"]:
                empty_count += 1
    print(f"datasets: {len(gt)}, total pieces: {total}, empty-extracted: {empty_count}")
    print("per type:", dict(type_count))
