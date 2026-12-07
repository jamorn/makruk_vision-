"""
preprocess_v2 — segmentation ที่สะอาดกว่าของเดิม (สำหรับ A/B ทดสอบ)

ไอเดียหลัก (ตามที่ตกลงกัน):
  1. select ด้วยสี (white/red)  -> union mask
  2. invert select / remove BG  -> เอาเฉพาะบริเวณตัวหมาก
  3. largest central contour + floodFill(seed) -> เติม "ภายใน" ของทรงให้เป็นชิ้นเดียว
     (แก้ contour แตก / รูรั่ว ภายในตัวหมาก)
  4. ลบ effect:
       - glow : ตรวจ is_active ก่อน ( detect_active_glow ) แล้วตัด glow ออกจาก silhouette
       - ring/highlight ภายใน : ใช้ floodFill เติมหลังขอบ contour -> ข้างในเรียบ
  5. แยกผลลัพธ์เป็น 2 เลน:
       - silhouette (ทรงล้วน)   -> feature: ratio/fill/gap/px/vector/hu/r_mean
       - inner_texture (ภาพดิบใน mask) -> feature: ring_minima/radial_edge

ข้อห้าม:
  * ห้าม fill สีทับ inner_texture (จะทำให้ ring_minima/bia_up แยกไม่ได้)
  * glow ต้อง detect ก่อนลบ (ไม่เช่นนั้นเสีย is_active)

ไฟล์นี้ "ไม่แตะ" build_dict.py — import ฟังก์ชันเดิมมาใช้ซ้ำ
"""

import cv2
import numpy as np

from build_dict import (
    remove_overlays,
    classify_side,
    detect_active_glow,
    extract_silhouette,
    build_piece_mask,
    largest_central_contour,
    radial_edge_profile,
    ring_minima,
    gap_features,
    SHAPE_SIZE,
)


# ---------------------------------------------------------------------------
# Stage: clean silhouette (select -> remove bg -> fill interior -> remove glow)
# ---------------------------------------------------------------------------
def clean_silhouette(cell_bgr: np.ndarray):
    """
    คืน dict:
      {
        "sil":     filled+cleaned silhouette (uint8, เต็ม cell, 0/255),
        "bbox":    (x1,y1,x2,y2) หรือ None,
        "is_active": bool (glow),
        "hsv":     HSV ของภาพ cleaned,
        "cleaned": ภาพหลัง remove_overlays,
        "side":    white/red,
      }
    """
    cleaned = remove_overlays(cell_bgr)
    hsv = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV)
    side = classify_side(hsv)

    # 1) select สี + largest central contour (ของเดิมให้ silhouette เบื้องต้น)
    sil_crop, bbox = extract_silhouette(hsv)

    out = {
        "sil": np.zeros(hsv.shape[:2], np.uint8),
        "bbox": bbox,
        "is_active": False,
        "hsv": hsv,
        "cleaned": cleaned,
        "side": side,
    }
    if bbox is None:
        return out

    # 2) detect glow "ก่อน" ทำอะไร (ต้องเก็บ feature นี้ไว้)
    is_active = detect_active_glow(hsv, bbox)
    out["is_active"] = is_active

    # sil_crop คือ silhouette ของ bbox ที่ already filled (extract_silhouette ทำ drawContours FILLED)
    x1, y1, x2, y2 = bbox
    H, W = hsv.shape[:2]

    # วาง sil_crop กลับเข้า full-cell canvas
    full = np.zeros((H, W), np.uint8)
    ch, cw = sil_crop.shape
    full[y1:y1 + ch, x1:x1 + cw] = sil_crop

    # 3) fill interior ให้เป็นชิ้นเดียว: floodFill จาก seed=centroid contour
    full = _flood_fill_interior(full)

    # 4) remove glow: ถ้า is_active ให้ erode ขอบรอบนอกออกเล็กน้อย (glow อยู่ที่ขอบนอก)
    if is_active:
        # glow = วงสว่างล้อมรอบ -> ตัดด้วย erosion 1 รอบเพื่อดึงทรงจริงเข้า
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        full = cv2.erode(full, k, iterations=1)

    # smooth ขอบ (ปิดรูกระต่าย) โดยไม่บวมตัว
    kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    full = cv2.morphologyEx(full, cv2.MORPH_CLOSE, kk, iterations=1)

    out["sil"] = full
    # recalc bbox จาก sil จริง
    ys, xs = np.nonzero(full)
    if xs.size > 0:
        out["bbox"] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return out


def _flood_fill_interior(sil: np.ndarray) -> np.ndarray:
    """
    เติม "ภายใน" ทรงให้ทึบ: ใช้ขอบ contour ปิดรูรั่ว แล้ว draw filled contour.
    (เทียบเท่า floodFill จาก centroid เพื่อกันหลุมภายในตัวหมาก)
    """
    contours, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return sil
    largest = max(contours, key=cv2.contourArea)
    filled = np.zeros_like(sil)
    cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)
    return filled


# ---------------------------------------------------------------------------
# Feature ชุด A: ทรงล้วน (จาก silhouette ที่ทำความสะอาดแล้ว)
# ---------------------------------------------------------------------------
def features_shape_clean(seg: dict) -> dict:
    sil = seg["sil"]
    bbox = seg["bbox"]
    if bbox is None:
        return _empty_shape()

    x1, y1, x2, y2 = bbox
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)
    crop = sil[y1:y2, x1:x2]

    # r_mean
    ys, xs = np.nonzero(sil)
    if xs.size > 0:
        cx, cy = xs.mean(), ys.mean()
        r_mean = float(np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2).mean())
    else:
        r_mean = 0.0

    resized = cv2.resize(crop, SHAPE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    norm = float(np.linalg.norm(resized))
    if norm > 0:
        resized /= norm

    moments = cv2.moments(crop)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = [-np.sign(v) * np.log10(abs(v) + 1e-30) for v in hu]

    # gap จาก sil โดยตรง (สัดส่วนช่องว่างเทียบค่าภาพเต็ม cell)
    H, W = sil.shape[:2]
    gap_top = float(ys.min()) / H
    gap_bottom = float(H - 1 - ys.max()) / H
    gap_lr = float(xs.min() + (W - 1 - xs.max())) / (2.0 * W)

    return {
        "vector": resized.flatten().tolist(),
        "hu": [float(v) for v in hu_log],
        "ratio": round(float(h) / float(w), 4),
        "fill": round(float(np.count_nonzero(crop)) / float(h * w), 4),
        "px": float(np.count_nonzero(sil)),
        "r_mean": round(r_mean, 2),
        "gap_top": round(gap_top, 4),
        "gap_bottom": round(gap_bottom, 4),
        "gap_lr": round(gap_lr, 4),
        "piece_h": round(float(h) / H, 4),
        "piece_w": round(float(w) / W, 4),
    }


def _empty_shape() -> dict:
    return {
        "vector": [0.0] * (SHAPE_SIZE[0] * SHAPE_SIZE[1]),
        "hu": [0.0] * 7,
        "ratio": 0.0, "fill": 0.0, "px": 0.0, "r_mean": 0.0,
        "gap_top": 0.0, "gap_bottom": 0.0, "gap_lr": 0.0,
        "piece_h": 0.0, "piece_w": 0.0,
    }


# ---------------------------------------------------------------------------
# Feature ชุด B: texture (จากภาพดิบใน silhouette — ยกเว้น glow ที่ตัด edge ออก)
# ---------------------------------------------------------------------------
def features_texture_raw(seg: dict) -> dict:
    """
    ring_minima / radial_edge: คำนวณจากภาพ cleaned (ไม่ fill สีทับ)
    แต่ใช้ mask ที่ตัด glow แล้ว (seg['sil']) เพื่อไม่ให้ glow กลบ texture
    """
    cleaned = seg["cleaned"]
    hsv = seg["hsv"]
    bbox = seg["bbox"]
    if bbox is None:
        return {"ring_minima": 0, "radial_edge": [0.0, 0.0, 0.0]}

    ring_min = ring_minima(cleaned, hsv, bbox)
    radial_edge = radial_edge_profile(cleaned, hsv, bbox)
    return {"ring_minima": int(ring_min), "radial_edge": radial_edge}


# ---------------------------------------------------------------------------
# รวม feature (compatible กับ dictionary เดิม)
# ---------------------------------------------------------------------------
def extract_features_v2(inner_bgr: np.ndarray) -> dict:
    seg = clean_silhouette(inner_bgr)
    if seg["bbox"] is None:
        return {
            "vector": [0.0] * (SHAPE_SIZE[0] * SHAPE_SIZE[1]),
            "hu": [0.0] * 7,
            "ratio": 0.0, "fill": 0.0, "px": 0.0, "r_mean": 0.0,
            "ring_minima": 0,
            "radial_edge": [0.0, 0.0, 0.0],
            "gap_top": 0.0, "gap_bottom": 0.0, "gap_lr": 0.0,
            "piece_h": 0.0, "piece_w": 0.0,
            "is_active": seg["is_active"],
            "side": seg["side"],
            "empty": True,
        }

    feat = {}
    feat.update(features_shape_clean(seg))
    feat.update(features_texture_raw(seg))
    feat["is_active"] = seg["is_active"]
    feat["side"] = seg["side"]
    feat["empty"] = False
    return feat


if __name__ == "__main__":
    # smoke test บน cell เดียว
    from build_dict import BASE_DIR
    import sys
    img = cv2.imread(str(BASE_DIR / "test_images" / "test5.png"))
    H, W = img.shape[:2]
    cell = img[int(H * 2 / 8):int(H * 3 / 8), int(W * 0 / 8):int(W * 1 / 8)]  # r2,c0
    f = extract_features_v2(cell)
    print("v2 features (test5 r2c0):")
    for k in ("ratio", "fill", "px", "r_mean", "gap_top", "gap_lr",
              "ring_minima", "radial_edge", "side", "empty"):
        print(f"  {k:12s}= {f.get(k)}")
