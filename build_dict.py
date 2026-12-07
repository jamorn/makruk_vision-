from pathlib import Path
import json
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DICT_PATH = BASE_DIR / "dictionary.json"
SAMPLES_DIR = BASE_DIR / "samples"

COLS = ["ก", "ข", "ค", "ง", "จ", "ฉ", "ช", "ญ"]
SIDES = ("white", "red")
PIECES = ("khun", "khon", "met", "ma", "rua", "bia", "bia_up")

POWER = {
    "khun": "khun", "khon": "khon", "met": "met", "ma": "ma",
    "rua": "rua", "bia": "bia", "bia_up": "met",
}

SHAPE_SIZE = (32, 32)

# --- color thresholds (spec) ---
WHITE_S_MAX = 60         # ผ่อนจาก 45 เพื่อเก็บหมากขาวครบ (เดิม mask แตก หัวขุนขาด)
WHITE_V_MIN = 160        # ผ่อนจาก 185 (หญ้า/พื้นยังไม่ถูกจับ ตรวจแล้ว)
RED_H_LOW = (0, 10)
RED_H_HIGH = (165, 179)
RED_S_MIN = 70
RED_V_MIN = 80

# --- inner circle (bia vs bia_up) ---
INNER_DARK_POS_THRESHOLD = 0.45  # ถ้าวงเข้มในสุดอยู่ใกล้ center กว่า = bia_up


# ---------------------------------------------------------------------------
# Dictionary I/O
# ---------------------------------------------------------------------------
def load_dictionary(path: Path = DICT_PATH) -> dict:
  if path.exists():
    with path.open("r", encoding="utf-8") as f:
      data = json.load(f)
  else:
    data = {}
  for side in SIDES:
    data.setdefault(side, {})
    for piece in PIECES:
      data[side].setdefault(piece, [])
  return data


def save_dictionary(data: dict, path: Path = DICT_PATH) -> None:
  with path.open("w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Cell crop
# ---------------------------------------------------------------------------
def crop_inner_cell(
    img: np.ndarray,
    board_box: tuple[int, int, int, int],
    col_idx: int,
    row_idx: int,
    pad_ratio: float = 0.18,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
  x1, y1, x2, y2 = board_box
  bw = (x2 - x1) / 8.0
  bh = (y2 - y1) / 8.0
  cx1 = int(round(x1 + col_idx * bw))
  cy1 = int(round(y1 + row_idx * bh))
  cx2 = int(round(x1 + (col_idx + 1) * bw))
  cy2 = int(round(y1 + (row_idx + 1) * bh))
  cell = img[cy1:cy2, cx1:cx2]
  h, w = cell.shape[:2]
  wp = int(round(w * pad_ratio))
  hp = int(round(h * pad_ratio))
  inner = cell[hp : h - hp, wp : w - wp]
  inner_box = (cx1 + wp, cy1 + hp, cx2 - wp, cy2 - hp)
  return inner, inner_box


# ---------------------------------------------------------------------------
# Color masks (spec)
# ---------------------------------------------------------------------------
def white_mask(hsv: np.ndarray) -> np.ndarray:
  h, s, v = cv2.split(hsv)
  return (((s < WHITE_S_MAX) & (v > WHITE_V_MIN)).astype(np.uint8)) * 255


def red_mask(hsv: np.ndarray) -> np.ndarray:
  h, s, v = cv2.split(hsv)
  low = (h >= RED_H_LOW[0]) & (h <= RED_H_LOW[1])
  high = (h >= RED_H_HIGH[0]) & (h <= RED_H_HIGH[1])
  hue_ok = low | high
  return ((hue_ok & (s > RED_S_MIN) & (v > RED_V_MIN)).astype(np.uint8)) * 255


# ---------------------------------------------------------------------------
# Overlay / glow handling
# ---------------------------------------------------------------------------
def remove_overlays(bgr: np.ndarray) -> np.ndarray:
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  green = cv2.inRange(hsv, (35, 45, 60), (90, 255, 255))
  if np.count_nonzero(green) == 0:
    return bgr
  green = cv2.dilate(green, np.ones((5, 5), np.uint8), iterations=1)
  return cv2.inpaint(bgr, green, 3, cv2.INPAINT_TELEA)


def detect_active_glow(hsv: np.ndarray, bbox) -> bool:
  """glow = วงกลมสว่างล้อมรอบตัวหมาก (backlight) — 60% coverage + 24% brightness"""
  if bbox is None:
    return False
  h, s, v = cv2.split(hsv)
  v = v.astype(np.float32)
  x1, y1, x2, y2 = bbox
  cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
  r_piece = max(x2 - x1, y2 - y1) / 2.0
  H, W = v.shape
  Y, X = np.ogrid[:H, :W]
  dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
  ang = np.arctan2(Y - cy, X - cx)
  band = (dist > r_piece * 1.05) & (dist < r_piece * 1.7)
  grass = (h >= 30) & (h <= 95) & (s > 60)
  bright = (v > 238) & (~grass)
  nb = 36
  sector = ((ang + np.pi) / (2 * np.pi) * nb).astype(int) % nb
  cov = 0
  bright_vals = []
  for b in range(nb):
    sel = band & (sector == b)
    if sel.sum() == 0:
      continue
    ratio = float(bright[sel].mean())
    bright_vals.append(ratio)
    if ratio > 0.15:
      cov += 1
  if not bright_vals:
    return False
  return cov / nb >= 0.60 and float(np.mean(bright_vals)) >= 0.24


# ---------------------------------------------------------------------------
# Shape mask = UNION(white, red)  [shape-first: ไม่ขึ้นกับสี]
# ---------------------------------------------------------------------------
def build_piece_mask(hsv: np.ndarray) -> np.ndarray:
  m = cv2.bitwise_or(white_mask(hsv), red_mask(hsv))
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
  m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
  m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
  return m


def largest_central_contour(mask: np.ndarray) -> tuple[np.ndarray, float]:
  # [แก้ไขตรงนี้] ลบการทำ morphologyEx ซ้ำจาก build_piece_mask ออก เพื่อไม่ให้ขอบตัวหมากบวมเกินจริงและดึง noise ข้างเคียงเข้ามารวม
  n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
  if n <= 1:
    return np.zeros_like(mask), 0.0
  H, W = mask.shape[:2]
  cy, cx = H / 2.0, W / 2.0
  best = -1
  best_score = -1.0
  total = float(mask.size)
  for i in range(1, n):
    area = stats[i, cv2.CC_STAT_AREA]
    # [แก้ไขตรงนี้] ขยับเกณฑ์พื้นที่ขั้นต่ำจาก 0.02 เป็น 0.025 เพื่อกรองเศษ noise ขนาดเล็กแถวกึ่งกลางช่องออกก่อนคิดคะแนน
    if area < 0.025 * total:
      continue
    dist = np.hypot(cents[i][0] - cx, cents[i][1] - cy) / max(H, W)
    score = area * (1.0 - dist)
    if score > best_score:
      best_score = score
      best = i
  if best < 0:
    return np.zeros_like(mask), 0.0
  area_ratio = stats[best, cv2.CC_STAT_AREA] / total
  return (labels == best).astype(np.uint8) * 255, area_ratio


# ---------------------------------------------------------------------------
# Side classification (จากสี เท่านั้น — แยกทีหลัง)
# ---------------------------------------------------------------------------
def classify_side(hsv: np.ndarray) -> str:
  w_px = int(np.count_nonzero(white_mask(hsv)))
  r_px = int(np.count_nonzero(red_mask(hsv)))
  return "white" if w_px >= r_px else "red"


# ---------------------------------------------------------------------------
# Silhouette (union) + features
# ---------------------------------------------------------------------------
def extract_silhouette(hsv: np.ndarray) -> tuple[np.ndarray, tuple | None]:
  """ใช้ union mask (ทรงหมาก ไม่ขึ้นกับสี) -> contour กลางใหญ่สุด -> filled"""
  piece_mask = build_piece_mask(hsv)
  comp, area_ratio = largest_central_contour(piece_mask)
  if area_ratio < 0.03:
    return np.zeros(piece_mask.shape, np.uint8), None
  contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
  if not contours:
    return np.zeros(piece_mask.shape, np.uint8), None
  largest = max(contours, key=cv2.contourArea)
  filled = np.zeros_like(comp)
  cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)
  x, y, w, h = cv2.boundingRect(largest)
  return filled[y : y + h, x : x + w], (x, y, x + w, y + h)


def radial_edge_profile(bgr: np.ndarray, hsv: np.ndarray, bbox) -> list[float]:
  """
    วัดการกระจายของ edge energy ภายใน silhouette แบ่งเป็น 3 วงแหวนรัศมี
    (inner 0-0.45, mid 0.45-0.75, outer 0.75-1.0) — ไม่พึ่งสี (H/S/V)

    เบี้ยตั้ง (bia)     : มีสัน/ขอบที่ zone นอก -> outer สูง (~0.25-0.33)
    เบี้ยหงาย (bia_up) : เรียบที่ขอบนอก, ลวดลายกลาง -> outer ต่ำ (~0.06-0.07)

    คืน [inner_ratio, mid_ratio, outer_ratio] (ผลรวม = 1 โดยประมาณ)
  """
  if bbox is None:
    return [0.0, 0.0, 0.0]

  # filled silhouette (global) จาก mask ตัวหมาก
  piece_mask = build_piece_mask(hsv)
  cnts, _ = cv2.findContours(piece_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
  if not cnts:
    return [0.0, 0.0, 0.0]
  big = max(cnts, key=cv2.contourArea)
  sil = np.zeros(piece_mask.shape, np.uint8)
  cv2.drawContours(sil, [big], -1, 255, thickness=cv2.FILLED)

  # grayscale + min-max stretch เฉพาะใน sil (ลดผลของสีพื้น/สีหมาก)
  gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
  vals = gray[sil > 0]
  if vals.size == 0:
    return [0.0, 0.0, 0.0]
  gmin, gmax = float(vals.min()), float(vals.max())
  gn = (gray - gmin) / (gmax - gmin + 1e-6)

  # Sobel magnitude
  gx = cv2.Sobel(gn, cv2.CV_32F, 1, 0, ksize=3)
  gy = cv2.Sobel(gn, cv2.CV_32F, 0, 1, ksize=3)
  mag = np.sqrt(gx * gx + gy * gy)

  # centroid + rmax (normalize รัศมีด้วยขอบจริงของ sil)
  M = cv2.moments(sil)
  if M["m00"] == 0:
    return [0.0, 0.0, 0.0]
  cx = M["m10"] / M["m00"]
  cy = M["m01"] / M["m00"]
  ys, xs = np.nonzero(sil)
  rmax = float(np.max(np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2))) + 1e-6

  H, W = mag.shape[:2]
  Y, X = np.ogrid[:H, :W]
  dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / rmax

  # ตัด edge ขอบนอกออก (erode) เพื่อไม่ให้ edge หมาก-vs-หญ้า กลบ
  sil_er = cv2.erode(sil, np.ones((5, 5), np.uint8))
  inside = sil_er > 0

  total = float(mag[inside].sum()) + 1e-6
  zones = [(0.0, 0.45), (0.45, 0.75), (0.75, 1.01)]
  prof = []
  for a, b in zones:
    z = inside & (dist >= a) & (dist < b)
    prof.append(float(mag[z].sum()) / total if z.any() else 0.0)
  return [round(p, 4) for p in prof]


def ring_minima(cleaned: np.ndarray, hsv: np.ndarray, bbox) -> int:
  """
    นับ ring ในเบี้ย (bia vs bia_up) — หลัก radial intensity signal + prominence
      1. remove bg : union mask -> largest central contour, เติม bg = mean
      2. ตัดขอบ    : crop bbox เฉพาะเบี้ย + Gaussian blur (ลด grain)
      3. radial sig : 24 bins จาก centroid, ใช้เฉพาะ r < 0.85 (ตัดไฮไลต์/กริดรอบนอก)
      4. นับ local minima ด้วย prominence >= 0.1 (นับเฉพาะ ring จริง)
    bia (2 ring)    : minima >= 1
    bia_up (1 ring) : minima == 0 (กลางเรียบ เป็นหล่อตื้น)
    ผลทดสอบ LOSO: 100% (90/90)
  """
  if bbox is None:
    return 0
  piece_mask = build_piece_mask(hsv)
  comp, area = largest_central_contour(piece_mask)
  if area < 0.03:
    return 0
  ys, xs = np.nonzero(comp)
  if xs.size < 20:
    return 0
  x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
  piece = cleaned[y1:y2 + 1, x1:x2 + 1]
  mask = comp[y1:y2 + 1, x1:x2 + 1]
  if piece.size == 0:
    return 0

  gray = cv2.cvtColor(piece, cv2.COLOR_BGR2GRAY).astype(np.float32)
  gray = cv2.GaussianBlur(gray, (5, 5), 0)
  inside_vals = gray[mask > 0]
  if inside_vals.size == 0:
    return 0
  gray[mask == 0] = float(inside_vals.mean())

  ys, xs = np.nonzero(mask)
  cx, cy = xs.mean(), ys.mean()
  rmax = float(np.max(np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2))) + 1e-6
  nb = 24
  prof = np.zeros(nb)
  H, W = gray.shape[:2]
  Y, X = np.mgrid[0:H, 0:W]
  d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / rmax
  for i in range(nb):
    m = (d >= i / nb) & (d < (i + 1) / nb) & (mask > 0)
    if m.any():
      prof[i] = gray[m].mean()

  # ใช้เฉพาะ r < 0.85 (ตัดโซนนอก: ไฮไลต์/เส้นกริด)
  core = int(nb * 0.85)
  sig = prof[:core]
  rng = float(sig.max() - sig.min()) + 1e-6
  p = sig / rng
  n = len(p)
  prominence = 0.1
  minima = 0
  for i in range(2, n - 2):
    if p[i] <= p[i - 1] and p[i] <= p[i + 1]:
      leftmax = p[i - 2:i].max()
      rightmax = p[i + 1:i + 3].max()
      if min(leftmax, rightmax) - p[i] >= prominence:
        minima += 1
  return int(minima)


def gap_features(hsv: np.ndarray) -> dict:
  """
    วัดช่องว่างรอบตัวหมากภายในช่อง grid (normalize ด้วยขนาดช่อง)
      - gap_top    : ช่องว่างบน / H   (rua เตี้ย -> สูง ~0.30 ; khun/khon ~0.11)
      - gap_lr     : ช่องว่างซ้าย+ขวา / 2W  (khon ผอม -> สูง ; khun อ้วน -> ต่ำ)
      - piece_h/w  : ขนาดหมากเทียบช่อง
    rua: gap_top > 0.20 | khun: gap_lr < 0.12 | khon: gap_lr >= 0.12
  """
  H, W = hsv.shape[:2]
  piece_mask = build_piece_mask(hsv)
  comp, area = largest_central_contour(piece_mask)
  out = {"gap_top": 0.0, "gap_bottom": 0.0, "gap_lr": 0.0, "piece_h": 0.0, "piece_w": 0.0}
  if area < 0.03:
    return out
  ys, xs = np.nonzero(comp)
  if ys.size == 0:
    return out
  x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
  out["gap_top"] = round(float(y1) / H, 4)
  out["gap_bottom"] = round(float(H - 1 - y2) / H, 4)
  out["gap_lr"] = round(float(x1 + (W - 1 - x2)) / (2.0 * W), 4)
  out["piece_h"] = round(float(y2 - y1 + 1) / H, 4)
  out["piece_w"] = round(float(x2 - x1 + 1) / W, 4)
  return out


def extract_features(inner_bgr: np.ndarray) -> dict:
  """
    Shape-first:
      - silhouette จาก union mask (ทรง)
      - vector / hu / ratio / fill : shape features -> classify piece type
      - inner_ring : ตำแหน่งวงใน (bia vs bia_up)
      - side : white/red (แยกทีหลัง จากสี)
      - is_active : glow
  """
  cleaned = remove_overlays(inner_bgr)
  hsv = cv2.cvtColor(cleaned, cv2.COLOR_BGR2HSV)

  side = classify_side(hsv)
  sil, bbox = extract_silhouette(hsv)
  is_active = detect_active_glow(hsv, bbox)
  radial_edge = radial_edge_profile(cleaned, hsv, bbox)
  ring_min = ring_minima(cleaned, hsv, bbox)
  gaps = gap_features(hsv)

  # [แก้ไขตรงนี้] กำหนด ratio = 0.0 ให้ชัดเจนเมื่อ bbox เป็น None เพื่อใช้เป็นตัวกันช่องว่าง/ภาพที่หาตัวหมากไม่เจอไม่ให้ถูกนำไปเทียบทรงผิดๆ
  if bbox is None:
    return {
        "vector": [0.0] * (SHAPE_SIZE[0] * SHAPE_SIZE[1]),
        "hu": [0.0] * 7,
        "ratio": 0.0,
        "fill": 0.0,
        "px": 0.0,
        "r_mean": 0.0,
        "ring_minima": 0,
        "radial_edge": [0.0, 0.0, 0.0],
        "gap_top": 0.0,
        "gap_bottom": 0.0,
        "gap_lr": 0.0,
        "piece_h": 0.0,
        "piece_w": 0.0,
        "is_active": False,
        "side": side,
        "empty": True,
    }

  x1, y1, x2, y2 = bbox
  h = max(1, y2 - y1)
  w = max(1, x2 - x1)

  # mean radius จาก centroid ของ silhouette (สำหรับแยก khun vs khon)
  _ys, _xs = np.nonzero(sil)
  if _xs.size > 0:
    _cx = _xs.mean()
    _cy = _ys.mean()
    r_mean = float(np.sqrt((_xs - _cx) ** 2 + (_ys - _cy) ** 2).mean())
  else:
    r_mean = 0.0

  resized = cv2.resize(sil, SHAPE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
  norm = float(np.linalg.norm(resized))
  if norm > 0:
    resized /= norm

  moments = cv2.moments(sil)
  hu = cv2.HuMoments(moments).flatten()
  hu_log = [-np.sign(v) * np.log10(abs(v) + 1e-30) for v in hu]

  return {
      "vector": resized.flatten().tolist(),
      "hu": [float(v) for v in hu_log],
      "ratio": round(float(h) / float(w), 4),
      "fill": round(float(np.count_nonzero(sil)) / float(h * w), 4),
      "px": float(np.count_nonzero(sil)),  # ขนาด absolute (silPx) สำหรับแยก khun/khon
      "r_mean": round(r_mean, 2),  # mean radius จาก centroid (แยก khun/khon)
      "ring_minima": ring_min,  # จำนวน local minima ใน radial profile (bia=2 ring, bia_up=1 ring)
      "radial_edge": radial_edge,
      "gap_top": gaps["gap_top"],
      "gap_bottom": gaps["gap_bottom"],
      "gap_lr": gaps["gap_lr"],
      "piece_h": gaps["piece_h"],
      "piece_w": gaps["piece_w"],
      "is_active": bool(is_active),
      "side": side,
      "empty": False,
  }


def extract_outer_shape_vector(img_crop: np.ndarray, out_size: tuple = SHAPE_SIZE) -> list[float]:
  return extract_features(img_crop)["vector"]


# ---------------------------------------------------------------------------
# Matching — shape-first: จับชนิดจากทรง (ไม่แยกฝั่ง) แล้วค่อยรวม side
# ---------------------------------------------------------------------------
def match_piece(
    features: dict,
    piece_dict: dict,
    silhouette_weight: float = 1.0,
    hu_weight: float = 0.02,
    ratio_weight: float = 0.5,
    radial_edge_weight: float = 2.0,
    max_dist: float = 1.2,  # [แก้ไขตรงนี้] เพิ่มเพดานระยะทางสูงสุด เพื่อลด false positive เมื่อระยะห่างห่างเกินไป
) -> tuple[str, str, float]:
  """
    จับชนิดหมากจาก shape features (รวมทุกฝั่งใน dictionary)
    - shape gate: vector + hu + ratio
    - แยก bia vs bia_up: radial_edge (edge energy per radius zone)
    คืน (piece, side, dist)
  """
  side_out = features.get("side", "unknown")

  # [แก้ไขตรงนี้] คืน "empty" ทันทีหากเป็นช่องว่างหรือสัดส่วนเป็น 0 เพื่อไม่ให้ช่องว่างถูกฝืนจับคู่เป็นตัวหมาก (ลด noise/false positive)
  if features.get("empty", False) or features.get("ratio", 0.0) <= 0.0:
    return "empty", side_out, float("inf")

  vec = np.array(features["vector"], dtype=np.float32)
  hu = np.array(features["hu"], dtype=np.float32)
  ratio = features["ratio"]
  r_edge = np.array(features.get("radial_edge", [0.0, 0.0, 0.0]), dtype=np.float32)

  best_piece = "unknown"
  best_dist = float("inf")
  for side_name, pieces in piece_dict.items():
    for piece_name, samples in pieces.items():
      # [แก้ไขตรงนี้] ข้ามคีย์สถานะที่ไม่ใช่ตัวหมาก ("empty", "unknown") เพื่อไม่ให้เอาข้อมูลว่างหรือข้อมูลไม่ชัดเจนมาปนกับการคำนวณระยะทาง
      if piece_name in ("empty", "unknown"):
        continue
      for s in samples:
        if s.get("empty", False):
          continue
        d_sil = float(np.linalg.norm(vec - np.array(s["vector"], dtype=np.float32)))
        d_hu = float(np.linalg.norm(hu - np.array(s["hu"], dtype=np.float32)))
        d_ratio = abs(ratio - s["ratio"])
        # radial_edge ใช้เฉพาะ bia/bia_up เพื่อแยกทรงกลมสองแบบ (โดยไม่พึ่งสี)
        d_edge = 0.0
        if piece_name in ("bia", "bia_up"):
          s_edge = np.array(s.get("radial_edge", [0.0, 0.0, 0.0]), dtype=np.float32)
          d_edge = float(np.linalg.norm(r_edge - s_edge))
        dist = (silhouette_weight * d_sil + hu_weight * d_hu +
                ratio_weight * d_ratio + radial_edge_weight * d_edge)
        if dist < best_dist:
          best_dist = dist
          best_piece = piece_name

  # [แก้ไขตรงนี้] หากระยะห่างต่ำสุดยังเกิน max_dist ให้คืน "unknown" แทนการฝืนทายชื่อตัวหมากเพื่อลด false positive
  if best_dist > max_dist:
    return "unknown", side_out, round(best_dist, 4)

  return best_piece, side_out, round(best_dist, 4)


# ---------------------------------------------------------------------------
# CLI add sample
# ---------------------------------------------------------------------------
def add_sample_from_file(sample_path: Path, side: str, piece: str, dict_path: Path = DICT_PATH) -> int:
  img = cv2.imread(str(sample_path), cv2.IMREAD_UNCHANGED)
  if img is None:
    raise FileNotFoundError(f"ไม่พบไฟล์รูป: {sample_path}")
  if img.ndim == 3 and img.shape[2] == 4:
    img = img[:, :, :3]
  feat = extract_features(img)
  # [แก้ไขตรงนี้] ป้องกันการบันทึก sample ที่หาตัวหมากไม่เจอ (empty) ลง dictionary เพราะจะทำให้ template เพี้ยนและเพิ่ม false positive
  if feat.get("empty", False):
    raise ValueError(f"ไม่พบตัวหมากในภาพ (empty): {sample_path}")
  data = load_dictionary(dict_path)
  data[side][piece].append(feat)
  save_dictionary(data, dict_path)
  return len(data[side][piece])


def add_sample_from_board(board_img_path: Path, board_box, coord: str, side: str, piece: str,
                          pad_ratio: float = 0.18, dict_path: Path = DICT_PATH) -> int:
  img = cv2.imread(str(board_img_path), cv2.IMREAD_COLOR)
  if img is None:
    raise FileNotFoundError(f"ไม่พบรูปกระดาน: {board_img_path}")
  col_idx = COLS.index(coord[0])
  row_idx = 8 - int(coord[1:])
  inner, _ = crop_inner_cell(img, board_box, col_idx, row_idx, pad_ratio)
  feat = extract_features(inner)
  # [แก้ไขตรงนี้] ป้องกันการบันทึก sample ที่หาตัวหมากไม่เจอ (empty) จากช่องกระดานลง dictionary เพื่อรักษาความแม่นยำของข้อมูลอ้างอิง
  if feat.get("empty", False):
    raise ValueError(f"ไม่พบตัวหมากที่ช่อง {coord} ในรูป: {board_img_path}")
  data = load_dictionary(dict_path)
  data[side][piece].append(feat)
  save_dictionary(data, dict_path)
  return len(data[side][piece])


if __name__ == "__main__":
  print("shape-first build_dict — ใช้ add_sample_from_file / add_sample_from_board")