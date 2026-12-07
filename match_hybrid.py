"""
match_hybrid — Quick-Sort Tree (divide & conquer) ตามทรงจริงของหมากรุกไทย

หลักการ: ตัดตัวที่รู้จักออกไปทีละตัว (elimination) — ที่เหลือคือ "โคน"

ลำดับการแยก:
  1. กลม?       : fill>0.70 & ratio 0.95-1.08          (99%)
                  -> ring_minima >= 1 => bia ; else bia_up (100%)
  2. เม็ด?      : z-score(px) < -1.2                     (100%)
  3. ม้า?       : ratio > 1.35                            (~85%)
  4. เรือ?      : gap_top>0.20 & gap_lr<0.13 & ratio>0.68 (100%)
  5. ขุน?       : gap_lr < 0.12 (อ้วนลงพุง)               (~92%)
  6. ที่เหลือ   : => khon (โคน)  ← ไม่ใช่ตัวอื่น ก็คือโคน
"""


def _mean(v):
    return float(sum(v)) / len(v) if v else 0.0


def _std(v):
    if len(v) < 2:
        return 1e-6
    m = _mean(v)
    return float((sum((x - m) ** 2 for x in v) / len(v)) ** 0.5) + 1e-6


def match_hybrid(features, piece_dict):
    """
    piece_dict: {side: {piece: [features...]}}
    คืน (piece, score, method)
    """
    side = features["side"]
    f = features
    ratio = f["ratio"]
    fill = f["fill"]
    samples = piece_dict.get(side, {})

    # side stats สำหรับ z-score px (จากทุก piece ในฝั่งเดียวกัน)
    pxs = [s["px"] for p, lst in samples.items() for s in lst]
    px_mean = _mean(pxs)
    px_sd = _std(pxs)
    z_px = (f["px"] - px_mean) / px_sd

    # --- 1. กลม? (bia-group) : fill สูง + ทรงกลม (ratio ~1) ---
    if fill > 0.70 and 0.95 <= ratio <= 1.08:
        if f.get("ring_minima", 0) >= 1:
            return "bia", 0.0, "rule-bia"
        return "bia_up", 0.0, "rule-bia_up"

    # --- 2. เม็ด? : เล็กผิดปกติ (z-score ของขนาด) ---
    if z_px < -1.2:
        return "met", 0.0, "rule-met"

    # --- 3. ม้า? : เพรียวสูง ไม่มีส่วนแบน ---
    if ratio > 1.35:
        return "ma", 0.0, "rule-ma"

    # --- 4. เรือ? : เตี้ย + อ้วน (ช่องบนเยอะ, ข้างคับ, ไม่ผอม) ---
    if (f.get("gap_top", 0.0) > 0.20 and f.get("gap_lr", 0.0) < 0.13
            and ratio > 0.68):
        return "rua", 0.0, "rule-rua"

    # --- 5. ขุน? : อ้วนลงพุง (ช่องว่างข้างน้อย) ---
    if f.get("gap_lr", 0.0) < 0.12:
        return "khun", 0.0, "rule-khun"

    # --- 6. ที่เหลือ => โคน ---
    return "khon", 0.0, "fallback-khon"
