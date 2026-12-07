"""
match_v3.py — post-rule สำหรับแยก bia / bia_up ด้วย ring_minima

พบว่า bia_up ทั้ง 8 ตัวใน dataset มี ring_minima = 0 ครบ
และ bia ส่วนใหญ่มี ring_minima >= 1
=> ใช้ ring_minima เป็น deterministic override หลัง vector-match
   (ไม่พึ่งจำนวน sample ของ bia ที่มากกว่า bia_up)

เรียกหลัง match_piece: ถ้าผลเป็น bia หรือ bia_up ให้ตัดสินใหม่ด้วย ring_minima
ทิ้งส่วนอื่น (khon/khun/met/...) ของ match_piece ไว้เหมือนเดิม
"""

from build_dict import match_piece


def match_piece_v3(features: dict, piece_dict: dict, **kw):
    piece, side, dist = match_piece(features, piece_dict, **kw)

    # override เฉพาะกลุ่มกลม (bia <-> bia_up)
    if piece in ("bia", "bia_up"):
        rmin = int(features.get("ring_minima", 0))
        # bia_up = เรียบ/หล่อตื้น -> ไม่มี ring minima
        # bia    = มี ring (ขอบ/สัน) -> minima >= 1
        piece = "bia" if rmin >= 1 else "bia_up"

    return piece, side, dist
