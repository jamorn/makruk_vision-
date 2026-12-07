from pathlib import Path
import json
import cv2
import numpy as np

from build_dict import (
    BASE_DIR,
    DICT_PATH,
    extract_features,
    extract_silhouette,
    load_dictionary,
    match_piece,
    save_dictionary,
)

TEST_IMAGES_DIR = BASE_DIR / "test_images"
OUTPUTS_DIR = BASE_DIR / "outputs"

# (side, piece, expected_is_active)
GROUND_TRUTH: dict[str, tuple[str, str, bool]] = {
    "one_piece_1.png": ("red", "rua", False),
    "one_piece_2.png": ("red", "rua", False),
    "one_piece_3.png": ("white", "khun", False),
    "one_piece_4.png": ("white", "bia", True),     # bia + glow
    "one_piece_5.png": ("red", "ma", False),
    "one_piece_6.png": ("red", "ma", False),
    "one_piece_7.png": ("red", "bia", False),
    "one_piece_8.png": ("red", "bia", False),
    "one_piece_9.png": ("white", "bia", False),    # bia normal
    "one_piece_10.png": ("red", "khon", False),
    "one_piece_11.png": ("white", "rua", False),
    "one_piece_12.png": ("empty", "empty", False),
    "one_piece_13.png": ("empty", "empty", False),
    "one_piece_14.png": ("empty", "empty", False),
    "one_piece_15.png": ("red", "ma", False),
    "one_piece_16.png": ("white", "bia_up", False),  # เบี้ยหงาย + noise 4 มุม
    "one_piece_17.png": ("white", "bia_up", True),   # เบี้ยหงาย + glow
    "one_piece_18.png": ("white", "bia_up", False),  # เบี้ยหงาย normal
}

SAVE_VERIFIED = False  # ปิดเพื่อไม่ให้ปนกับ seed


def load_image(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    return img


def silhouette_ascii(mask, width: int = 14) -> str:
    if mask is None or mask.size == 0:
        return "  (no silhouette)"
    h, w = mask.shape[:2]
    tw = width
    th = max(6, int(round(tw * h / max(1, w))))
    a = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_AREA)
    return "\n".join("  " + "".join("#" if v > 100 else "." for v in row) for row in a)


def run_test(save_verified: bool = False) -> dict:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    side_ok = piece_ok = active_ok = 0
    total = 0

    print("=" * 78)
    print(" TEST LABELS — shape-first: piece (shape) / side (color) / is_active")
    print("=" * 78)

    for fname, (gt_side, gt_piece, gt_active) in GROUND_TRUTH.items():
        img = load_image(TEST_IMAGES_DIR / fname)
        if img is None:
            print(f"[MISSING] {fname}")
            continue

        total += 1
        feats = extract_features(img)
        pred_side = feats["side"]
        pred_active = feats.get("is_active", False)

        print("-" * 78)
        print(f"{fname}  GT=({gt_side}/{gt_piece}, active={gt_active})")

        s_ok = (pred_side == gt_side)
        a_ok = (pred_active == gt_active)

        if gt_side == "empty":
            p_ok = feats["empty"]
            print(f"  -> side={pred_side} empty={feats['empty']} | EMPTY {'OK' if p_ok else 'FAIL'}")
            side_ok += int(s_ok)
            piece_ok += int(p_ok)
            active_ok += int(a_ok)
            results.append({"file": fname, "gt_side": gt_side, "pred_side": pred_side,
                            "gt_piece": gt_piece, "ok": bool(s_ok and p_ok and a_ok)})
            continue

        # shape-first: match ไม่ต้องส่ง side
        dict_data = load_dictionary(DICT_PATH)
        pred_piece, _, dist = match_piece(feats, dict_data)
        p_ok = (pred_piece == gt_piece)

        print(f"  -> piece={pred_piece} side={pred_side} active={pred_active} "
              f"inner_ring={feats.get('inner_ring')} dist={dist}")
        print(f"     SHAPE {'OK' if p_ok else 'FAIL'} | SIDE {'OK' if s_ok else 'FAIL'} | "
              f"ACTIVE {'OK' if a_ok else 'FAIL'}")

        side_ok += int(s_ok)
        piece_ok += int(p_ok)
        active_ok += int(a_ok)

        if p_ok and save_verified:
            dict_data[gt_side][gt_piece].append(feats)
            save_dictionary(dict_data, DICT_PATH)

        results.append({"file": fname, "gt_side": gt_side, "gt_piece": gt_piece,
                        "pred_side": pred_side, "pred_piece": pred_piece,
                        "pred_active": pred_active, "dist": dist,
                        "ok": bool(s_ok and p_ok and a_ok)})

    print("=" * 78)
    print(f"SHAPE (piece): {piece_ok}/{total}")
    print(f"SIDE  (white/red): {side_ok}/{total}")
    print(f"ACTIVE: {active_ok}/{total}")
    print("=" * 78)

    with (OUTPUTS_DIR / "test_labels_results.json").open("w", encoding="utf-8") as f:
        json.dump({"summary": {"shape": piece_ok, "side": side_ok,
                               "active": active_ok, "total": total},
                   "results": results}, f, ensure_ascii=False, indent=2)
    return {"shape": piece_ok, "side": side_ok, "active": active_ok, "total": total}


if __name__ == "__main__":
    run_test(save_verified=SAVE_VERIFIED)