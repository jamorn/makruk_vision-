from google.colab import drive
import cv2
import matplotlib.pyplot as plt
import numpy as np

drive.mount("/content/drive")

# ปรับ path ให้ตรงกับไฟล์ใน Google Drive ของคุณ
IMG_PATH = "/content/drive/MyDrive/makruk_vision/ds1_vs_test5_diff.jpg"


def slice_diff_board_8x8(
    diff_bgr: np.ndarray, top_extend_ratio: float = 0.16
) -> list[list[tuple[int, int, np.ndarray]]]:
  h, w = diff_bgr.shape[:2]
  cell_h = h / 8.0
  cell_w = w / 8.0
  ext_y = int(round(cell_h * top_extend_ratio))

  grid: list[list[tuple[int, int, np.ndarray]]] = []
  for r in range(8):
    row: list[tuple[int, int, np.ndarray]] = []
    for c in range(8):
      y1 = max(0, int(round(r * cell_h)) - ext_y)
      y2 = min(h, int(round((r + 1) * cell_h)))
      x1 = max(0, int(round(c * cell_w)))
      x2 = min(w, int(round((c + 1) * cell_w)))
      row.append((r, c, diff_bgr[y1:y2, x1:x2]))
    grid.append(row)
  return grid


def extract_cell_shape_from_diff(
    cell_bgr: np.ndarray, out_size: int = 64
) -> dict:
  h, w = cell_bgr.shape[:2]
  gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)

  px = max(1, int(round(w * 0.10)))
  py_bot = max(1, int(round(h * 0.06)))
  sub = gray[: h - py_bot, px : w - px]

  _, fg = cv2.threshold(sub, 35, 255, cv2.THRESH_BINARY)

  k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
  k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
  fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open, iterations=1)
  fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close, iterations=2)

  n_cc, labels, stats, cents = cv2.connectedComponentsWithStats(fg, 8)
  sh, sw = sub.shape[:2]
  cx_ref, cy_ref = sw / 2.0, sh * 0.55
  min_area = 0.03 * fg.size

  best_idx = -1
  best_score = -1.0
  for i in range(1, n_cc):
    area = stats[i, cv2.CC_STAT_AREA]
    if area < min_area:
      continue
    dist = np.hypot(cents[i][0] - cx_ref, cents[i][1] - cy_ref) / max(sw, sh)
    score = area * max(0.15, 1.0 - dist)
    if score > best_score:
      best_score = score
      best_idx = i

  if best_idx < 0:
    return {
        "empty": True,
        "mask": np.zeros((out_size, out_size), dtype=np.uint8),
        "edge": np.zeros((out_size, out_size), dtype=np.uint8),
        "wh_ratio": 0.0,
        "hw_ratio": 0.0,
    }

  comp = ((labels == best_idx).astype(np.uint8)) * 255
  cnts, _ = cv2.findContours(
      comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  largest = max(cnts, key=cv2.contourArea)

  filled = np.zeros_like(comp)
  cv2.drawContours(filled, [largest], -1, 255, thickness=cv2.FILLED)

  bx, by, bw, bh = cv2.boundingRect(largest)
  crop_mask = filled[by : by + bh, bx : bx + bw]

  scale = (out_size * 0.78) / max(bw, bh)
  nw = max(1, int(round(bw * scale)))
  nh = max(1, int(round(bh * scale)))
  resized_mask = cv2.resize(crop_mask, (nw, nh), interpolation=cv2.INTER_AREA)
  _, resized_mask = cv2.threshold(resized_mask, 127, 255, cv2.THRESH_BINARY)

  canvas_mask = np.zeros((out_size, out_size), dtype=np.uint8)
  ox = (out_size - nw) // 2
  oy = (out_size - nh) // 2
  canvas_mask[oy : oy + nh, ox : ox + nw] = resized_mask

  edge = cv2.morphologyEx(
      canvas_mask, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)
  )

  return {
      "empty": False,
      "mask": canvas_mask,
      "edge": edge,
      "wh_ratio": round(float(bw) / max(1, bh), 4),
      "hw_ratio": round(float(bh) / max(1, bw), 4),
  }


diff_img = cv2.imread(IMG_PATH)
assert diff_img is not None, f"เปิดไฟล์ไม่ได้: {IMG_PATH}"

grid = slice_diff_board_8x8(diff_img)
found = []

for row in grid:
  for r, c, cell in row:
    info = extract_cell_shape_from_diff(cell)
    if not info["empty"]:
      found.append((r, c, cell, info))
      print(
          f"Cell ({r},{c}) -> wh={info['wh_ratio']}, hw={info['hw_ratio']}"
      )

# แสดงผล mask ของตัวหมากที่พบแบบเรียงกริดดูง่ายๆ
if found:
  cols_plot = 8
  rows_plot = (len(found) + cols_plot - 1) // cols_plot
  fig, axes = plt.subplots(rows_plot, cols_plot, figsize=(cols_plot * 2, rows_plot * 2))
  axes = np.array(axes).reshape(-1)
  for idx, ax in enumerate(axes):
    ax.axis("off")
    if idx < len(found):
      r, c, _, info = found[idx]
      ax.imshow(info["mask"], cmap="gray")
      ax.set_title(f"({r},{c}) w/h={info['wh_ratio']}", fontsize=8)
  plt.tight_layout()
  plt.show()