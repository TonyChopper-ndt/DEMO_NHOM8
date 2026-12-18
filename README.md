# NHOM8 — Demo YOLO Object Detection (Flutter Android)

Ứng dụng di động **Flutter** minh họa đề tài **YOLO / TensorFlow Detect Object** — nhận diện đa vật thể thời gian thực bằng mô hình **Ultralytics YOLOv8n (80 lớp COCO)** chạy trực tiếp trên thiết bị Android (**On-device · `tflite_flutter` · 0 byte gửi ra ngoài**).

---

## Thành phần nộp bài (Nhóm 8)

| STT | Nội dung | Đường dẫn |
| :-: | :--- | :--- |
| 1 | **Source code Flutter** | Toàn bộ mã nguồn trong thư mục [`lib/`](lib/), [`android/`](android/), [`assets/`](assets/), [`test/`](test/) |
| 2 | **Slide thuyết trình** | [`docs/Nhom 8 yolo.pdf`](docs/Nhom%208%20yolo.pdf) |
| 3 | **Tài liệu hướng dẫn** | [`docs/Tai_lieu_huong_dan_nhom8.md`](docs/Tai_lieu_huong_dan_nhom8.md) · [`docs/Tai_lieu_huong_dan_nhom8.pdf`](docs/Tai_lieu_huong_dan_nhom8.pdf) · [`docs/Tai_lieu_huong_dan_nhom8.docx`](docs/Tai_lieu_huong_dan_nhom8.docx) |
| 4 | **Video Demo trên YouTube** | 👉 [**Xem Video Demo tại đây**](https://www.youtube.com/shorts/idcaQKlGgEo) |

---

## Chức năng chính
- **Camera trực tiếp (Real-time):** Quét luồng camera trước/sau theo thời gian thực, vẽ nhiều khung bao màu sắc theo từng lớp vật thể + nhãn song ngữ Việt/Anh + % độ tin cậy + FPS/ms.
- **Thư viện / Chụp ảnh:** Chọn ảnh từ máy hoặc chụp ảnh mới để YOLOv8n khoanh vùng và đếm số lượng từng loại vật thể.
- **Điều khiển trực tiếp:** Thanh kéo chỉnh **Ngưỡng tin cậy (Confidence Threshold 25%–90%)**, bật/tắt nhãn song ngữ, bảng đếm vật thể theo từng lớp và hộp thông số kỹ thuật mô hình (biểu tượng `i`).

## Công nghệ sử dụng
- **Framework:** Flutter (Dart `^3.14.2`) · Android Studio
- **Mô hình AI:** Ultralytics **YOLOv8n** (`assets/models/yolov8n.tflite`, `3.4 MB`, đầu vào `[1, 512, 512, 3]` → đầu ra `[1, 84, 5376]`, 80 lớp COCO)
- **Bộ thực thi On-device:** `tflite_flutter` (TensorFlow Lite Runtime cho Flutter) tải từ `pub.dev`
- **Hậu xử lý:** Giải mã đủ 80 lớp COCO + lọc trùng theo từng lớp **Per-class NMS (IoU = 0.45)** trong **Worker Isolate**.

## Hướng dẫn chạy nhanh (3 bước)
1. Clone hoặc Download ZIP repo về đường dẫn **không dấu tiếng Việt** (vd: `D:\DEMO_NHOM8`).
2. Mở thư mục bằng **Android Studio** → bấm **Get dependencies** (hoặc chạy `flutter pub get`).
3. Chọn máy ảo Android (hoặc điện thoại Android) → bấm nút **`▶` (Run)** là chạy ngay.
