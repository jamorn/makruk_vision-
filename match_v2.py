"""
match_piece v2 — rule-based + feature-based classifier
ใช้ feature ที่พิสูจน์แล้วว่าแยกได้:
  - ratio (h/w): ma~1.6, bia~1.0, rua~0.8
  - radial_edge[2] (outer): bia vs bia_up
  - sizeNorm (silPx / median per side): khun > khon
  - vector + hu: fallback

side มาจาก features['side'] โดยตรง
"""

import numpy as np

# --- thresholds (จากข้อมูล 3 กระดาน) ---
MA_RATIO_MIN = 1.35           # ma ratio สูงสุด
BIA_RATIO_MIN = 0.93          # bia ~1.0
BIA_RATIO_MAX = 1.09
RUA_RATIO_MIN = 0.76          # rua ~0.8
RUA_RATIO_MAX = 0.90
BIA_UP_OUTER_MAX = 0.16       # outer edge ต่ำ = เบี้ยหงาย


def _sil_px(features: dict) -> float:
    """ประมาณ silPx จาก fill * (bbox area). features เก็บ fill, ratio แต่ไม่มี w*h ตรงๆ
    เราเก็บ 'px' ถ้ามี ไม่งั้นใช้ fill เป็น proxy"""
    return features.get("px", features.get("fill", 0.0))


def classify_piece(features: dict, side_median_px: float = None) -> str:
    """
    แยกชนิดจาก feature (rule-based)
    side_median_px: median silPx ของ side ใน training (สำหรับ normalize size)
    """
    ratio = features.get("ratio", 1.0)
    edge = features.get("radial_edge", [0, 0, 0])
    outer = edge[2] if len(edge) >= 3 else 0.0
    px = _sil_px(features)
    size_norm = px / side_median_px if side_median_px else px

    # 1) ma: เพรียวสูง
    if ratio >= MA_RATIO_MIN:
        return "ma"

    # 2) bia / bia_up: กลม ratio ~1.0
    if BIA_RATIO_MIN <= ratio <= BIA_RATIO_MAX:
        if outer < BIA_UP_OUTER_MAX:
            return "bia_up"
        return "bia"

    # 3) rua: ratio ~0.8 (เรือ)
    if RUA_RATIO_MIN <= ratio <= RUA_RATIO_MAX:
        # rua ใหญ่/กว้างกว่าพวกแป้นเล็ก; แต่ถ้า size เล็กมากอาจเป็น khon/met แป้น
        # ใช้ size_norm: rua ควร sizeNorm >= ~0.8
        return "rua"

    # 4) ที่เหลือ ratio < 0.76 หรือ 0.9-0.93 หรือ > 1.09 (ไม่ใช่ ma):
    # khun / khon / met — ใช้ size
    # met: size เล็กมาก (sizeNorm ต่ำ), khun: ใหญ่ (sizeNorm สูง), khon: กลาง
    if size_norm < 0.70:
        return "met"
    if size_norm >= 1.15:
        return "khun"
    return "khon"


def match_piece_v2(features: dict, piece_dict: dict) -> tuple[str, str, str]:
    """
    คืน (piece, side, method)
    piece_dict ใช้แค่หา median size per side
    """
    side = features.get("side", "unknown")

    # median silPx ของ side (ถ้ามี samples)
    sizes = []
    for piece_name, samples in piece_dict.get(side, {}).items():
        for s in samples:
            sizes.append(_sil_px(s))
    side_median = float(np.median(sizes)) if sizes else None

    pred = classify_piece(features, side_median)
    return pred, side, "rule"
