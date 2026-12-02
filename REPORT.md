# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603303
Link fork GitHub: https://github.com/hhuuphucc/K5-L2-DAY18-TranNguyenHuuPhuc-2A202603303-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Local (GPU NVIDIA GeForce RTX 3050 Ti Laptop)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả đối chiếu từ lệnh `labels` sau khi rà nhãn hai tập ảnh thật:
- Tập `test_real` (24 ảnh, còn 107 `car`, 32 `person`): giữ nguyên 139, chỉnh 0, thêm 0, xóa 4.
- Tập `real_train` (30 ảnh, còn 140 `car`, 14 `person`): giữ nguyên 151, chỉnh 0, thêm 3, xóa 26.

Lỗi gán nhãn phổ biến của bộ nhãn gán sẵn (YOLO26x) là nhận nhầm phần nắp capo xe gắn camera ở dải dưới cùng ảnh (`y` khoảng 266–300) thành `car` như ở `r053.jpg` và `r058.jpg`, đồng thời bỏ sót người đi bộ kích thước nhỏ hoặc đứng gần nhau (ở `r058.jpg` phải thêm 3 box `person`). Một trường hợp khó quyết định là các mảnh xe bị cắt sát biên ảnh như ở `r027.jpg` (mép trái) và `r024.jpg` (mép phải); do phần nhìn thấy quá hẹp và thiếu đặc trưng đầy đủ của xe, mình quyết định xóa để tránh làm nhiễu quá trình huấn luyện và đánh giá.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 52.8 | 61.7 | 43.9 | 82.5 |
| synth_only | 33.9 | 37.8 | 30.0 | 97.3 |

Mô hình `synth_only` đạt 97.3 AP50 trên ảnh mô phỏng nhưng giảm xuống còn 33.9 AP50 trên ảnh thật (chênh lệch 63.4 điểm). Quan sát `results/synth_only_misses.jpg` cho thấy ở `r028.jpg`, mô hình bỏ sót hàng loạt ô tô đỗ hai bên đường, người đi bộ ở xa và cả phần đầu xe bán tải trắng ở góc phải; tương tự ở `r013.jpg`, xe bán tải phía trước và xe trắng bị che khuất một phần bên phải đều bị bỏ sót. Nguyên nhân chính đến từ domain gap: ảnh thật có độ tương phản ánh sáng phức tạp, bóng râm đậm dưới tán cây, phản chiếu kính lái và kết cấu bề mặt xe/người tự nhiên khác hẳn với bề mặt mịn và ánh sáng đồng nhất trong môi trường mô phỏng CARLA.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Các lượt thử nghiệm được thực hiện theo nguyên tắc thay đổi từng yếu tố một từ `real_only` (`52.8` AP50), dùng ảnh mô phỏng lấy ngẫu nhiên theo `seed=0` từ tập `synth` (448 ảnh):

1. **`thu1` (30 thật + 200 synth, không aug):** Giả thuyết rằng bổ sung 200 ảnh CARLA giúp model học thêm nhiều mẫu `person` và `car`. Kết quả AP50 thật tăng từ `52.8` lên `61.8` (`car` `63.8`, `person` `59.7`). Quyết định: giữ hướng trộn synthetic và thử giảm số lượng xuống `100` ở `thu2` để kiểm tra tỉ lệ pha trộn.
2. **`thu2` (30 thật + 100 synth, không aug):** Giả thuyết giảm còn 100 ảnh mô phỏng sẽ tránh làm loãng ảnh thật. Kết quả đạt `57.2` AP50 (`car` `68.9`, `person` `45.4`), thấp hơn `thu1` do `person` thiếu mẫu. Quyết định: chọn mốc `200` ảnh synth từ `thu1` làm nền cho các lượt augmentation tiếp theo.
3. **`thu3` (30 thật + 200 synth + augmentation đơn giản):** Giả thuyết bật `fliplr=0.5`, biến đổi màu `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4` và `scale=0.2` sẽ tăng đa dạng góc nhìn và ánh sáng. Kết quả AP50 thật tăng lên `66.2` (`car` `67.0`, `person` `65.3`, Precision `81.5`). Quyết định: giữ bộ augmentation đơn giản này.
4. **`thu4` (30 thật + 200 synth + 200 aug nâng cao offline):** Giả thuyết dùng `offline` (`copies=1`, `style="fda"`, `paste_car=4`, `paste_person=2`, `apply_to="synth"`) sẽ kéo phân bố màu synth về gần ảnh thật và thêm vật nhỏ. Kết quả đạt `60.1` AP50 (Recall tăng lên `55.4`, nhưng thấp hơn `thu3`). Soát `results/thu4_augmented.jpg` cho thấy FDA trên một số ảnh đêm/đường ướt tạo vùng lóa trắng xanh giả trên mặt đường và một vài xe dán thêm hơi sát nhau ở gần bánh xe buýt; đồng thời tổng ảnh synth/aug lên 400 khiến 30 ảnh thật bị loãng khi chỉ chạy 400 bước. Quyết định: không dùng `offline` FDA ở bước tiếp theo mà tăng lặp ảnh thật và dùng `mosaic` online.
5. **`thu5` (90 thật (`real=3`) + 200 synth + aug đơn giản + `mosaic=0.5`, `imgsz=640`, `iterations=800`):** Giả thuyết lặp ảnh thật 3 lần để cân bằng tỉ lệ thật/synth, kết hợp `mosaic=0.5` và tăng độ phân giải `imgsz=640` với 800 bước sẽ phát hiện vật nhỏ và vật bị che khuất tốt hơn. Kết quả AP50 thật vọt lên **`79.0`** (`car` `79.0`, `person` `79.0`, Recall `74.8`, Precision `83.9`). Soát `results/thu5_batch.jpg` cho thấy các khung `mosaic`, lật ngang và thu phóng đều giữ box bám sát vật thể; xem `results/thu5_misses.jpg` thấy các xe bán tải và người đi bộ từng bị bỏ sót ở `r028.jpg`, `r013.jpg` nay đã được phát hiện chính xác.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 52.8 | 61.7 | 43.9 | 51.8 | 75.0 | 82.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.9 | 37.8 | 30.0 | 24.5 | 79.1 | 97.3 |
| thu5 | 90+200+0 | 800 | 640 | 10 | 79.0 | 79.0 | 79.0 | 74.8 | 83.9 | 100.0 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 66.2 | 67.0 | 65.3 | 54.0 | 81.5 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 61.8 | 63.8 | 59.7 | 50.4 | 79.5 | 99.8 |
| thu4 | 30+200+200 | 400 | 480 | 10 | 60.1 | 67.3 | 53.0 | 55.4 | 77.8 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 57.2 | 68.9 | 45.4 | 51.8 | 75.0 | 100.0 |

Cấu hình được chọn là **`thu5`**, đạt **79.0 AP50** trên tập `test_real`, cải thiện **+26.2 điểm AP50** so với baseline `real_only` (`52.8` AP50), trong đó lớp `person` tăng mạnh nhất từ `43.9` lên `79.0` (+35.1 điểm).

Giới hạn của việc đánh giá: cả quá trình chọn lọc và tinh chỉnh qua nhiều lượt thử nghiệm đều dựa trên **cùng một tập nhỏ 24 ảnh `test_real`**, nên điểm số có thể bị lạc quan hóa (overfitting vào tập chọn cấu hình) và chưa phản ánh hoàn toàn độ ổn định trên các bối cảnh đường phố mới ngoài tập này.
