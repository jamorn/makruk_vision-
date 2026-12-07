from pathlib import Path
import json
import cv2
import numpy as np
from build_dict import (
    BASE_DIR,
    COLS,
    DICT_PATH,
    crop_inner_cell,
    extract_outer_shape_vector,
    load_dictionary,
)

TEST_IMAGES_DIR = BASE_DIR / "test_images"
OUTPUTS_DIR = BASE_DIR / "outputs"


def has_green_hint(
    inner_bgr: np.ndarray, min_green_ratio: float = 0.015
) -> bool:
  """ตรวจว่ามีจุดวงกลมสีเขียวบอกตาเดินอยู่ภายในช่องไหม (ไม่ใช่ตัวหมาก)"""
  hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
  green_mask = cv2.inRange(hsv, (35, 50, 70), (90, 255, 255))
  green_ratio = float(np.count_nonzero(green_mask)) / float(green_mask.size)
  return green_ratio >= min_green_ratio


def has_active_glow(
    inner_bgr: np.ndarray, min_glow_ratio: float = 0.03
) -> bool:
  """ตรวจว่ามีแสงไฟเรืองสีส้ม/แดงด้านหลังตัวหมากที่กำลังถูกจับ (Active) ไหม"""
  hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
  glow_mask1 = cv2.inRange(hsv, (5, 90, 140), (22, 255, 255))
  glow_mask2 = cv2.inRange(hsv, (165, 80, 140), (180, 255, 255))
  glow_mask = cv2.bitwise_or(glow_mask1, glow_mask2)
  glow_ratio = float(np.count_nonzero(glow_mask)) / float(glow_mask.size)
  return glow_ratio >= min_glow_ratio


def detect_side_and_occupancy(
    inner_bgr: np.ndarray, min_fg_ratio: float = 0.04
) -> tuple[str, float, bool]:
  """
    คืนค่า: (status_or_side, ratio, has_move_hint)
    หากไม่มีตัวหมากจริง (แม้มีจุดเขียวหรือกรอบมุม 4 ด้าน) จะคืนค่า 'empty'
    """
  hint = has_green_hint(inner_bgr)

  hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
  white_mask = cv2.inRange(hsv, (0, 0, 185), (180, 75, 255))
  red_mask1 = cv2.inRange(hsv, (0, 65, 80), (15, 255, 255))
  red_mask2 = cv2.inRange(hsv, (165, 65, 80), (180, 255, 255))
  red_mask = cv2.bitwise_or(red_mask1, red_mask2)

  total = float(white_mask.size)
  white_ratio = float(np.count_nonzero(white_mask)) / total
  red_ratio = float(np.count_nonzero(red_mask)) / total
  combined_ratio = white_ratio + red_ratio

  if combined_ratio < min_fg_ratio:
    return "empty", round(combined_ratio, 4), hint

  if white_ratio >= red_ratio:
    return "white", round(white_ratio, 4), hint
  return "red", round(red_ratio, 4), hint


def match_piece_in_side(
    inner_bgr: np.ndarray,
    side: str,
    piece_dict: dict,
    max_dist_threshold: float = 0.85,
) -> tuple[str, float]:
  side_samples = piece_dict.get(side, {})
  has_any = any(len(v) > 0 for v in side_samples.values())
  if not has_any:
    return "untrained", 0.0

  vec = np.array(extract_outer_shape_vector(inner_bgr), dtype=np.float32)
  best_piece = "unknown"
  best_dist = float("inf")

  for piece_name, samples in side_samples.items():
    for s in samples:
      s_vec = np.array(s, dtype=np.float32)
      dist = float(np.linalg.norm(vec - s_vec))
      if dist < best_dist:
        best_dist = dist
        best_piece = piece_name

  if best_dist > max_dist_threshold:
    return "unknown", round(best_dist, 4)

  confidence = max(0.0, round(1.0 - (best_dist / max_dist_threshold), 4))
  return best_piece, confidence


def read_board(
    img_path: Path,
    board_box: tuple[int, int, int, int],
    pad_ratio: float = 0.18,
    min_fg_ratio: float = 0.04,
    dict_path: Path = DICT_PATH,
) -> list[dict]:
  img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
  if img is None:
    raise FileNotFoundError(f"เปิดรูปไม่ได้: {img_path}")

  piece_dict = load_dictionary(dict_path)
  results: list[dict] = []

  for row_idx in range(8):  # 0 = แถว 8 บนสุด, 7 = แถว 1 ล่างสุด
    rank = 8 - row_idx
    for col_idx in range(8):
      coord = f"{COLS[col_idx]}{rank}"
      inner, inner_box = crop_inner_cell(
          img, board_box, col_idx, row_idx, pad_ratio
      )
      side, ratio, hint = detect_side_and_occupancy(
          inner, min_fg_ratio=min_fg_ratio
      )

      if side == "empty":
        # ตัดจุดสีเขียว/กรอบมุม/ช่องว่างออกจากการเทียบรูปร่าง แล้วใส่ค่าแทน
        results.append({
            "coord": coord,
            "col": col_idx,
            "row": row_idx,
            "status": "empty",
            "side": "empty",
            "piece": "empty",
            "is_active": False,
            "has_move_hint": hint,
            "box": inner_box,
            "confidence": 1.0,
            "fg_ratio": ratio,
        })
        continue

      piece, confidence = match_piece_in_side(inner, side, piece_dict)
      active = has_active_glow(inner)
      results.append({
          "coord": coord,
          "col": col_idx,
          "row": row_idx,
          "status": "occupied",
          "side": side,
          "piece": piece,
          "is_active": active,
          "has_move_hint": hint,
          "box": inner_box,
          "confidence": confidence,
          "fg_ratio": ratio,
      })

  return results


def render_results(img_path: Path, results: list[dict], out_path: Path) -> None:
  OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
  canvas = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
  if canvas is None:
    return

  for item in results:
    if item["status"] != "occupied":
      continue
    x1, y1, x2, y2 = item["box"]
    if item.get("is_active"):
      color = (0, 255, 255)  # เหลืองเด่นสำหรับตัวที่กำลัง Active
    elif item["side"] == "white":
      color = (0, 220, 0)
    else:
      color = (0, 100, 255)

    active_tag = "*" if item.get("is_active") else ""
    label = f"{item['coord']}:{item['side'][0]}_{item['piece']}{active_tag}"

    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        canvas,
        label,
        (x1, max(14, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        color,
        1,
        cv2.LINE_AA,
    )

  cv2.imwrite(str(out_path), canvas)


def main() -> None:
  TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
  OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

  img_path = TEST_IMAGES_DIR / "image_81df4c.jpg"
  board_box = (520, 40, 1240, 760)

  results = read_board(img_path, board_box)
  occupied = [r for r in results if r["status"] == "occupied"]
  active_pieces = [r for r in occupied if r.get("is_active")]

  print(f"ตรวจพบช่องที่มีตัวหมากทั้งหมด {len(occupied)} ช่อง:")
  for item in occupied:
    print(
        f"  {item['coord']} -> side={item['side']}, piece={item['piece']}, "
        f"active={item['is_active']}, hint={item['has_move_hint']}, conf={item['confidence']}"
    )

  if active_pieces:
    print(
        "ตัวหมากที่กำลัง Active:",
        [f"{p['coord']} ({p['side']} {p['piece']})" for p in active_pieces],
    )

  render_results(img_path, results, OUTPUTS_DIR / "board_detected.png")
  with (OUTPUTS_DIR / "board_results.json").open("w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
  main()