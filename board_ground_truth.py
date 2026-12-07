"""
Ground truth สำหรับกระดาน full-board 3 กระดาน (test5, test6, test7)
board_box = เต็มภาพ (crop ขอบพิกัดออกแล้ว), แบ่ง 8x8 เท่ากัน

coords: COLS = ก ข ค ง จ ฉ ช ญ (ซ้าย->ขวา), rank 8 (บน) -> 1 (ล่าง)
"""

import cv2
import numpy as np
from pathlib import Path

from build_dict import BASE_DIR, COLS, remove_overlays, extract_features

TEST_IMAGES_DIR = BASE_DIR / "test_images"

# board -> { coord: (side, piece) }
BOARD_GT: dict[str, dict[str, tuple[str, str]]] = {
    "test5.png": {
        # white
        "ก3": ("white", "bia"),
        "ข3": ("white", "khon"),
        "ค1": ("white", "rua"),
        "ง6": ("white", "bia_up"),
        "จ3": ("white", "khun"),
        "ฉ3": ("white", "ma"),
        "ฉ4": ("white", "ma"),
        "ช5": ("white", "khon"),
        "ญ4": ("white", "bia"),
        # red
        "ก5": ("red", "bia"),
        "ข5": ("red", "bia"),
        "จ5": ("red", "bia"),
        "ฉ5": ("red", "bia"),
        "ข7": ("red", "khun"),
        "ข6": ("red", "khon"),
        "ค6": ("red", "ma"),
        "ช8": ("red", "rua"),
    },
    "test6.png": {
        # white
        "ข1": ("white", "rua"),
        "ญ1": ("white", "rua"),
        "ฉ1": ("white", "ma"),
        "จ2": ("white", "ma"),
        "ฉ2": ("white", "khun"),
        "ก3": ("white", "bia"),
        "ข3": ("white", "khon"),
        "ค3": ("white", "met"),
        "จ3": ("white", "khon"),
        "ช3": ("white", "bia"),
        "ญ3": ("white", "bia"),
        "ง4": ("white", "bia"),
        "ฉ4": ("white", "bia"),
        "จ5": ("white", "bia"),
        # red
        "ข8": ("red", "rua"),
        "จ8": ("red", "khun"),
        "ญ8": ("red", "rua"),
        "ค7": ("red", "khon"),
        "จ7": ("red", "met"),
        "ค6": ("red", "ma"),
        "จ6": ("red", "bia"),
        "ช6": ("red", "khon"),
        "ญ6": ("red", "bia"),
        "ก5": ("red", "bia"),
        "ข5": ("red", "bia"),
        "ฉ5": ("red", "bia"),
        "ช5": ("red", "bia"),
    },
    "test7.png": {
        # white
        "ข3": ("white", "rua"),
        "ช3": ("white", "rua"),
        "ญ3": ("white", "rua"),
        "ค1": ("white", "rua"),
        "ง5": ("white", "bia"),
        "จ2": ("white", "khun"),
        # red
        "ง6": ("red", "met"),
        "ญ8": ("red", "rua"),
        "ก2": ("red", "rua"),
        "ค7": ("red", "khun"),
        "ค6": ("red", "ma"),
        "ช6": ("red", "bia"),
        "ญ6": ("red", "bia"),
        "จ4": ("red", "bia"),
    },
}


def get_cell(board_name: str, coord: str) -> np.ndarray:
    """ดึง cell ของ coord จากกระดานเต็ม (board_box = เต็มภาพ)"""
    img = cv2.imread(str(TEST_IMAGES_DIR / board_name))
    H, W = img.shape[:2]
    col = COLS.index(coord[0])
    rank = int(coord[1])
    row = 8 - rank
    cx1 = int(round(W * col / 8))
    cy1 = int(round(H * row / 8))
    cx2 = int(round(W * (col + 1) / 8))
    cy2 = int(round(H * (row + 1) / 8))
    return img[cy1:cy2, cx1:cx2]


def build_samples(board_name: str) -> list[dict]:
    """คืน list ของ {coord, side, piece, features} สำหรับทุกหมากในกระดาน"""
    out = []
    for coord, (side, piece) in BOARD_GT[board_name].items():
        cell = get_cell(board_name, coord)
        feats = extract_features(cell)
        feats["side"] = side  # ใช้ GT side (สีจริง)
        out.append({"coord": coord, "side": side, "piece": piece, "features": feats})
    return out


if __name__ == "__main__":
    for board in BOARD_GT:
        samples = build_samples(board)
        n = len(samples)
        empties = sum(1 for s in samples if s["features"]["empty"])
        print(f"{board}: {n} labeled pieces, {empties} empty-extracted")
        from collections import Counter
        c = Counter(s["piece"] for s in samples)
        print("   ", dict(c))
