"""วาดกรอบเขียวของ slice_diff_board_8x8 (คัดจาก ref2.py)
ทับบน test6.png เพื่อดูด้วยตาว่าตีกรอบตรงช่องจริงหรือไม่
เปรียบเทียบ A) linear divide (ref2) กับ B) เส้นกริดจริงที่วัดได้
"""

import cv2
import numpy as np
from pathlib import Path


def slice_diff_board_8x8_boxes(h, w, top_extend_ratio=0.16):
  cell_h = h / 8.0
  cell_w = w / 8.0
  ext_y = int(round(cell_h * top_extend_ratio))
  out = []
  for r in range(8):
    for c in range(8):
      y1 = max(0, int(round(r * cell_h)) - ext_y)
      y2 = min(h, int(round((r + 1) * cell_h)))
      x1 = max(0, int(round(c * cell_w)))
      x2 = min(w, int(round((c + 1) * cell_w)))
      out.append((r, c, x1, y1, x2, y2))
  return out


def _peaks_1d(sig, min_dist):
  cand = [i for i in range(1, len(sig) - 1)
          if sig[i] < sig[i - 1] and sig[i] <= sig[i + 1]]
  cand.sort(key=lambda i: sig[i])
  chosen = []
  for i in cand:
    if all(abs(i - j) >= min_dist for j in chosen):
      chosen.append(i)
  return sorted(chosen)


def detect_grid_lines(img, n=8, debug=False):
  g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
  H, W = g.shape
  md = min(W, H) // (n * 2)
  xs = _peaks_1d(g.mean(axis=0), md)
  ys = _peaks_1d(g.mean(axis=1), md)
  if debug:
    print("raw xs", xs)
    print("raw ys", ys)
  return xs, ys


def main():
  root = Path(__file__).resolve().parent.parent
  img_path = root / "test_images" / "test6.png"
  img = cv2.imread(str(img_path))
  assert img is not None, f"open fail: {img_path}"
  h, w = img.shape[:2]
  out_dir = root / "outputs" / "grid_check"
  out_dir.mkdir(parents=True, exist_ok=True)

  boxes_ref = slice_diff_board_8x8_boxes(h, w)
  canvas_ref = img.copy()
  for (r, c, x1, y1, x2, y2) in boxes_ref:
    cv2.rectangle(canvas_ref, (x1, y1), (x2, y2), (0, 255, 0), 2)
  cv2.imwrite(str(out_dir / "test6_ref2_A_linear.png"), canvas_ref)

  xs, ys = detect_grid_lines(img, debug=True)
  canvas_meas = img.copy()
  for x in xs:
    cv2.line(canvas_meas, (int(x), 0), (int(x), h), (255, 0, 255), 1)
  for y in ys:
    cv2.line(canvas_meas, (0, int(y)), (w, int(y)), (255, 0, 255), 1)
  cv2.imwrite(str(out_dir / "test6_ref2_B_measured.png"), canvas_meas)

  canvas_both = img.copy()
  for (r, c, x1, y1, x2, y2) in boxes_ref:
    cv2.rectangle(canvas_both, (x1, y1), (x2, y2), (0, 255, 0), 1)
  for x in xs:
    cv2.line(canvas_both, (int(x), 0), (int(x), h), (255, 0, 255), 1)
  for y in ys:
    cv2.line(canvas_both, (0, int(y)), (w, int(y)), (255, 0, 255), 1)
  cv2.imwrite(str(out_dir / "test6_ref2_C_overlay.png"), canvas_both)
  print("saved to:", out_dir)


if __name__ == "__main__":
  main()
