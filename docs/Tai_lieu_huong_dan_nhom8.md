# TÀI LIỆU HƯỚNG DẪN – NHOM8 YOLO DETECT

**Môn:** Lập trình trên thiết bị di động - **Giáo viên :** Nguyễn Mạnh Hùng

**Đề tài:** YOLO & TensorFlow Detect Object – Nhận diện vật thể - **Nhóm** 08

| **Họ và tên**                   | **MSSV**    |
|---------------------------------|-------------|
| Nguyễn Đức Trường (nhóm trưởng) | 2380614167  |
| Nguyễn Bảo Khánh                | 2380614601  |
| Đinh Phạm Quang Trí             | 24820100056 |

## 1. Giới thiệu

App **DEMO_NHOM8** nhận diện **80 loại vật thể** (người, ghế, điện thoại, laptop, chai nước…) ngay trên điện thoại Android. App dùng mô hình **YOLOv8n** dạng **TensorFlow Lite**, chạy trực tiếp trên máy, **không gửi ảnh ra ngoài**.

Với mỗi vật thể, app cho biết:

| **Thông tin** | **Hiển thị trên app**                            |
|---------------|--------------------------------------------------|
| Tên vật thể   | Nhãn song ngữ Việt / Anh, ví dụ “Người (person)” |
| Vị trí        | Khung bao màu quanh vật                          |
| Độ tin cậy    | Phần trăm, ví dụ 87%                             |

## 2. Thư viện sử dụng (lấy từ pub.dev)

| **Thư viện**         | **Công dụng**                                |
|----------------------|----------------------------------------------|
| `tflite_flutter`     | Chạy mô hình TensorFlow Lite trên điện thoại |
| `camera`             | Lấy hình từ camera theo thời gian thực       |
| `image_picker`       | Chọn ảnh trong máy hoặc chụp ảnh mới         |
| `image`              | Xử lý, thu nhỏ ảnh trước khi đưa vào mô hình |
| `permission_handler` | Xin quyền dùng camera và thư viện ảnh        |

**Mô hình:** `assets/models/yolov8n.tflite` (3,4 MB). Đầu vào là ảnh 512 × 512, đầu ra gồm các khung kèm điểm cho 80 lớp COCO.

## 3. App xử lý một khung hình như thế nào

1.  **Lấy ảnh** từ camera hoặc từ ảnh đã chọn.
2.  **Thu nhỏ** ảnh về 512 × 512.
3.  **Chạy mô hình YOLOv8n** bằng `tflite_flutter`. Việc này chạy ở luồng riêng nên giao diện không bị giật.
4.  **Lọc ngưỡng tin cậy:** bỏ các khung có độ tin cậy thấp hơn thanh kéo.
5.  **Bỏ khung trùng (NMS):** nhiều khung cùng một vật thì giữ khung tốt nhất (IoU = 0,45).
6.  **Vẽ kết quả:** khung bao, tên vật, phần trăm, và đếm số lượng từng loại.

## 4. Cài đặt và chạy

1.  Tải dự án về đường dẫn **không dấu, không khoảng trắng**, ví dụ `D:\StudioProjects\DEMO_NHOM8`.

2.  Mở thư mục bằng VS Code hoặc Android Studio. Mở Terminal và gõ:

```
flutter pub get
```

3.  Mở máy ảo Android (ví dụ Pixel 7) hoặc cắm điện thoại Android.

4.  Chạy app:

```
flutter run --release
```

Nếu build bản release quá lâu, có thể chạy bản thường bằng lệnh `flutter run`.

5.  Lần đầu mở app, bấm **Cho phép** khi app xin quyền camera.

## 5. Các bước sử dụng

**Bước 1 – Camera thời gian thực**

- Mở app, camera tự chạy. Đưa vật thể vào khung hình: người, ghế, cốc, laptop…
- App vẽ **khung bao màu**, ghi **tên Việt/Anh** và **% độ tin cậy**.
- Bảng **“VẬT THỂ PHÁT HIỆN ĐƯỢC”** đếm số lượng từng loại.
- Bấm **Đổi camera** để chuyển giữa camera trước và sau.

**Bước 2 – Ngưỡng tin cậy**

- Kéo thanh **Ngưỡng tin cậy** xuống thấp (khoảng 25%): app hiện thêm nhiều vật hơn nhưng dễ đoán sai.
- Kéo lên cao (khoảng 90%): chỉ còn những vật app chắc chắn.

**Bước 3 – Nhận diện trên ảnh**

- Bấm **Chụp ảnh** (hoặc **Chọn ảnh**). App khoanh vùng và đếm từng loại vật thể trong ảnh.

**Bước 4 – Nhãn song ngữ và thông số mô hình**

- Bật/tắt **Hiển thị nhãn song ngữ (Việt / Anh)**.
- Bấm nút **i** ở góc trên: xem thông số YOLOv8n và danh sách 80 lớp COCO.

## 6. Lỗi thường gặp

| **Hiện tượng**                         | **Cách xử lý**                                                                                                     |
|----------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| VS Code báo rất nhiều lỗi đỏ           | Chưa tải gói, chạy `flutter pub get`                                                                               |
| Báo lỗi phiên bản SDK                  | Dự án cần Dart 3.14 trở lên, chạy `flutter upgrade`                                                                |
| App bản release mở ra là tắt           | Trong `android/app/build.gradle.kts`, khối `release` thêm `isMinifyEnabled = false` và `isShrinkResources = false` |
| “Chọn ảnh” ra màn hình đen trên máy ảo | Máy ảo chưa đăng nhập Google, dùng **Chụp ảnh** thay thế                                                           |
| Camera máy ảo chỉ thấy phòng ảo        | Bình thường. Máy ảo không có camera thật, YOLO vẫn nhận ra sofa, ghế, cốc…                                         |
| Máy ảo không có camera thật            | Mở máy ảo bằng lệnh `emulator -avd Pixel_7 -camera-front webcam0` để dùng webcam laptop                            |
