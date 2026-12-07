# Makruk Vision (หมากรุกไทย)

ระบบรู้จำตัวหมากรุกไทยจากภาพกระดาน ด้วย Computer Vision (OpenCV) — แยกทรงหมากด้วยสี + silhouette แล้วจำแนกชนิดด้วย rule-based / feature matching

## เป้าหมาย

ตรวจจับว่าช่องใดในกระดาน 8×8 มีตัวหมากอะไร (ขุน/โคน/เม็ด/ม้า/เรือ/เบี้ย/เบี้ยหงาย) ฝั่งไหน (ขาว/แดง) โดยไม่ต้องใช้ ML หนัก

## วิธีการโดยสรุป

1. **Grid (ext=0)** — แบ่งภาพกระดานเป็น 8×8 เท่า ๆ กัน `round(i*W/8)` (ยืนยันแล้วว่าให้กรอบตรงช่องจริง)
2. **Segmentation** — mask ด้วยสี (white/red ใน HSV) → union → largest central contour → fill silhouette
3. **Features** — ทรง (ratio, fill, gap_top, gap_lr, px, vector, hu, r_mean) + texture (ring_minima, radial_edge)
4. **Classifier** — rule-based elimination + vector matching เลือกชนิดหมาก

## โครงสร้างไฟล์

| ไฟล์ | หน้าที่ |
|---|---|
| `build_dict.py` | feature extraction หลัก + `match_piece` (v1) + จัดการ dictionary |
| `match_hybrid.py` | rule-based elimination tree (v2-rule) |
| `match_v2.py` | rule/feature-based classifier |
| `match_v3.py` | post-rule: แยก bia/bia_up ด้วย `ring_minima` |
| `preprocess_v2.py` | segmentation ใหม่ (clean+fill+remove glow) สำหรับทดสอบ |
| `pipeline_ab_test.py` | A/B เทียบ accuracy ระหว่าง pipeline |
| `cross_validate.py` | leave-one-dataset-out cross validation |
| `dataset_loader.py` | โหลด dataset จาก `dataset_dl/api_response.json` |
| `board_ground_truth.py` | ground truth ของ test5/6/7 (full-board) |
| `read_board.py` | อ่านทั้งกระดาน + วาดกรอบผลลัพธ์ |
| `ref-code/` | โค้ดอ้างอิง/ทดลอง (ref1–ref3, visualize) |

## ผลทดสอบ (Leave-one-dataset-out, 210 หมาก — `match_piece` v1)

> ตัวเลขชุดนี้เป็น metric ของ `match_piece` (vector matching) วัดแบบ LOSO ครบ 210 ตัว
> ต่างจากตัวเลข 92% ใน STATUS.md ซึ่งเป็นเพดานของ rule elimination (`match_hybrid`) ที่วัดเฉพาะชุดที่แยกได้

| Pipeline | Accuracy |
|---|---|
| Baseline (`extract_features` + `match_piece`) | 84.3% |
| + preprocess_v2 (clean+fill+remove glow) | 85.2% |
| + match_v3 post-rule (ring_minima) | **87.1%** |

## สถานะล่าสุด & งานที่ติดค้าง

ดูรายละเอียดเต็มใน [`STATUS.md`](~/makruk_vision/STATUS.md)

- **เพดานที่ล็อกไว้: 92% (46/50)** — silhouette แตะเพดานแล้ว (วัดเฉพาะชุดที่ rule แยกได้)
- **งานติดค้างหลัก: โคน (khon) vs ขุน (khun)** — โคนอ้วน 4 ตัวแยกไม่ได้:
  - `ds6 จ3`, `ds7 ง5`, `ds7 ค4`, `ds11 ค6`
  - สาเหตุ: silhouette ทับซ้อนกับขุนอ้วนทุก feature (px, fill, r_mean, ratio) — ไม่มีเส้นแบ่งธรรมชาติ
- **ยกเลิกแล้ว**: นับเส้นสร้อย / texture tracing (tune ยาก ลายไม่ clean)
- **ไม่แตะ**: `build_dict.py`, `match_hybrid.py` (คง rule `gap_lr < 0.12`)

### ทางที่อาจไปต่อได้ (> 92%)
- template matching / ML เล็ก ๆ บนภาพส่วนบน (คอ/อก) — ต้องเก็บ sample เพิ่ม
- texture features (GLCM/LBP) — ยังไม่ได้ทดสอบ

## งานทดลองล่าสุด (v2 / v3)

- `preprocess_v2.py` + `match_v3.py` เป็นการทดลองแยก pipeline (ไม่แตะของเดิม) เพื่อ A/B วัดผล
- post-rule `ring_minima` ดัน bia_up จาก 25% → 62% ในชุด LOSO 210 ตัว
- รันเทียบได้ด้วย `python3 pipeline_ab_test.py all`


## การใช้งาน

```bash
# ติดตั้ง dependency
pip install opencv-python numpy

# cross validation
python3 cross_validate.py both

# A/B test pipeline
python3 pipeline_ab_test.py all

# อ่านกระดานจากภาพ
python3 read_board.py
```

## สิ่งที่ไม่อยู่ใน repo (ดู `.gitignore`)

ไฟล์รูปภาพ, ผลลัพธ์ (`outputs/`), dataset (`dataset_dl/`), ไฟล์ binary ต่าง ๆ ไม่ถูก track เพื่อให้ repo เบา — ถ้าต้องการแชร์ข้อมูลให้ใช้ Git LFS หรือที่เก็บแยก
