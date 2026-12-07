from pathlib import Path
import cv2
import numpy as np


def make_dark_board_and_cells(
    img_path: str,
    out_dir: str = "outputs/dark_view",
    top_extend_ratio: float = 0.16,
    bg_threshold: int = 135,
):
  out_path = Path(out_dir)
  cells_dir = out_path / "cells"
  cells_dir.mkdir(parents=True, exist_ok=True)

  im = cv2.imread(img_path)
  if im is None:
    raise FileNotFoundError(f"เปิดไฟล์ไม่ได้: {img_path}")

  h, w = im.shape[:2]
  cw, ch = w / 8.0, h / 8.0
  ext_y = int(round(ch * top_extend_ratio))

  # 1. แปลงภาพเต็มกระดานให้เป็นโทนพื้นหลังดำ (กดพื้นไม้สีครีม/สว่างให้มืดลง)
  gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
  # ยืด contrast เฉพาะส่วนที่สว่างหรือมีลวดลายเด่นกว่าพื้นไม้ระดับกลาง
  dark_base = np.clip(
      (gray.astype(np.float32) - bg_threshold) * 2.2, 0, 255
  ).astype(np.uint8)
  edge_soft = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 110)

  # รวมความเด่นของตัวหมาก + ขอบโครงสร้างบนพื้นหลังดำ (BGR)
  dark_board = np.zeros_like(im)
  dark_board[:, :, 0] = np.maximum(dark_base, edge_soft)
  dark_board[:, :, 1] = dark_base
  dark_board[:, :, 2] = np.maximum(dark_base, edge_soft)

  # วาดกริด 8x8 อ่อนๆ และป้าย r,c เผื่อดูภาพรวม
  board_vis = dark_board.copy()
  for c in range(9):
    x = int(round(c * cw))
    cv2.line(board_vis, (x, 0), (x, h - 1), (60, 60, 60), 1)
  for r in range(9):
    y = int(round(r * ch))
    cv2.line(board_vis, (0, y), (w - 1, y), (60, 60, 60), 1)

  # 2. ตัดทีละ cell ตาม r,c (เผื่อขอบบนเล็กน้อย) แล้วเรียงเป็นแผ่นรวม 8x8 สีดำ
  cell_w_out, cell_h_out = 96, 96
  sheet = np.zeros((cell_h_out * 8, cell_w_out * 8, 3), dtype=np.uint8)

  for r in range(8):
    for c in range(8):
      x1 = max(0, int(round(c * cw)))
      x2 = min(w, int(round((c + 1) * cw)))
      y1 = max(0, int(round(r * ch)) - ext_y)
      y2 = min(h, int(round((r + 1) * ch)))

      cell_dark = dark_board[y1:y2, x1:x2]
      resized = cv2.resize(
          cell_dark, (cell_w_out, cell_h_out), interpolation=cv2.INTER_AREA
      )

      # ใส่ป้าย r,c มุมซ้ายบนบนพื้นดำ
      cv2.putText(
          resized,
          f"{r}{c}",
          (4, 14),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.42,
          (0, 255, 180),
          1,
          cv2.LINE_AA,
      )

      # เซฟราย cell เผื่อนำไปใช้ต่อ
      cv2.imwrite(str(cells_dir / f"cell_{r}{c}.png"), resized)

      # วางลงแผ่นรวม 8x8
      sy1, sy2 = r * cell_h_out, (r + 1) * cell_h_out
      sx1, sx2 = c * cell_w_out, (c + 1) * cell_w_out
      sheet[sy1:sy2, sx1:sx2] = resized

      # ใส่ป้าย r,c บนภาพกระดานเต็มด้วย
      bx = int(round(c * cw))
      by = int(round(r * ch))
      cv2.putText(
          board_vis,
          f"{r}{c}",
          (bx + 3, by + 13),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.35,
          (120, 255, 120),
          1,
          cv2.LINE_AA,
      )

  stem = Path(img_path).stem
  cv2.imwrite(str(out_path / f"dark_board_{stem}.png"), board_vis)
  cv2.imwrite(str(out_path / f"dark_cells_8x8_{stem}.png"), sheet)
  print("saved dark views to:", out_path)


if __name__ == "__main__":
  for f in ["test5.png", "test6.png", "test7.png"]:
    make_dark_board_and_cells(f"test_images/{f}")