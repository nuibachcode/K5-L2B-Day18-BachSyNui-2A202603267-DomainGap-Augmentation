# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603267
Link fork GitHub: https://github.com/nuibachcode/K5-L2B-Day18-BachSyNui-2A202603267-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, T4 GPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả chạy lệnh `python scripts/lab.py labels`:
- Tập `test_real` (24 ảnh): 106 `car`, 34 `person` · so với nhãn gán sẵn: giữ nguyên 138, chỉnh 0, thêm 2, xóa 5.
- Tập `real_train` (30 ảnh): 139 `car`, 13 `person` · so với nhãn gán sẵn: giữ nguyên 147, chỉnh 0, thêm 5, xóa 30.

Trong quá trình rà nhãn bằng mắt, lỗi phổ biến nhất của nhãn sơ bộ từ YOLO26x là gán thừa các vật thể quá nhỏ hoặc mờ ở xa (kích thước nhỏ hơn khoảng 12×12 pixel) và đôi khi bỏ sót xe hoặc người bị che khuất một phần. Trường hợp khó quyết định là các xe đỗ nối đuôi nhau thành hàng dài ở xa trong `r048.jpg` và `r069.jpg`, hoặc xe bị cắt một nửa ở rìa khung hình trong `r015.jpg` và `r028.jpg`, phải đối chiếu kỹ kích thước tối thiểu và chỉ vẽ box sát phần nhìn thấy được.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 49.1 | 63.9 | 34.4 | 68.5 |
| synth_only | 33.5 | 39.1 | 27.9 | 95.5 |

Khi chỉ train trên ảnh mô phỏng (`synth_only`), mô hình đạt tới 95.5 AP50 trên tập kiểm thử mô phỏng (`test_synth`) nhưng tụt xuống chỉ còn 33.5 AP50 trên ảnh thật (`test_real`), tạo ra domain gap lên tới 62.0 điểm. Quan sát `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình bỏ sót hàng loạt ô tô đỗ trong bãi và người đi bộ ở xa (kể cả chiếc SUV trắng lớn ở góc phải), còn ở `r020.jpg` mô hình cũng bỏ sót các xe van/ô tô ở xa hai bên đường. Nguyên nhân chính là sự khác biệt về ánh sáng, độ tương phản, bóng đổ gắt ngoài đời thực và kết cấu bề mặt/kiểu dáng xe cộ đa dạng hơn nhiều so với đồ họa sạch và phẳng của simulator CARLA.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trong cả bốn lượt thử nghiệm, ảnh mô phỏng được lấy mẫu từ 448 ảnh trong `data/images/synth` bằng `synth.count` (100 hoặc 200 ảnh) với `seed` mặc định `0`, không áp dụng bộ lọc điều kiện (`night`, `rain`, `fog`), không đặt ngưỡng `min_car`/`min_person` và không dùng `synth_exclude.txt`.

- **Lượt 1 (`thu1`)**: Giả thuyết rằng việc bổ sung 200 ảnh mô phỏng vào 30 ảnh thật (`real: 1`, `synth.count: 200`, không augmentation) sẽ giúp mô hình học thêm đa dạng hình dáng `car` và `person`. Kết quả AP50 thật tăng từ 49.1 lên **60.8** (`car`: 68.3, `person`: 53.2). Quyết định lượt sau: thử giảm lượng ảnh mô phỏng xuống 100 để kiểm tra xem tỷ lệ thật/mô phỏng cân bằng hơn có tốt hơn không.
- **Lượt 2 (`thu2`)**: Giữ nguyên cấu hình khác, chỉ giảm `synth.count` từ 200 xuống 100 (`real: 1`, không augmentation). Kết quả AP50 thật đạt **58.5** (`car`: 67.4, `person`: 49.5), thấp hơn `thu1` 2.3 điểm nhưng vẫn cao hơn `real_only` 9.4 điểm. Quyết định lượt sau: giữ mức 100 ảnh synth nhưng tăng lặp ảnh thật và bật augmentation đơn giản.
- **Lượt 3 (`thu3`)**: Giả thuyết rằng việc tăng lặp ảnh thật (`real: 2`, 60 lượt ảnh thật + 100 ảnh synth) kết hợp augmentation đơn giản lúc train (`fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.4`, `hsv_v: 0.4`, `scale: 0.3`) sẽ cải thiện khả năng tổng quát hóa. Kết quả AP50 thật đạt **64.8** (`car`: 67.2, `person`: 62.4, Recall: 60.0) — đây là tổ hợp cho kết quả tốt nhất trong sáu lượt (tăng 6.3 điểm so với `thu2`, dù do đổi đồng thời `real` và `augment` nên chưa tách riêng được đóng góp của từng yếu tố). Kiểm tra `results/thu3_batch.jpg` (các ảnh `r066.jpg`, `r051.jpg`, `train-s-03-0020.jpg`) thấy vật thể rõ nét, màu sắc tự nhiên và box bám sát vật thể sau khi scale. Quyết định lượt sau: giữ `real: 2` và `synth.count: 100`, thử chuyển sang tổ hợp augmentation nâng cao.
- **Lượt 4 (`thu4`)**: Giữ `real: 2`, `synth.count: 100`, bật tổ hợp augmentation nâng cao gồm đổi phong cách FDA (`style: "fda"`), dán vật thể nhỏ (`paste_person: 2`, `paste_car: 1`, `copies: 1`, `apply_to: "synth"`) và ghép ảnh lúc train (`mosaic: 0.8`, `mixup: 0.15`, kèm `fliplr: 0.5`). Kết quả AP50 thật đạt **61.6** (`car`: 67.6, `person`: 55.7), thấp hơn `thu3` 3.2 điểm. Quan sát `results/thu4_augmented.jpg` gợi ý giả thuyết rằng biến đổi FDA trên các ảnh mô phỏng ban đêm hoặc sương mù tạo ra các quầng sáng/màu loang bất thường và vật thể dán thêm đôi chỗ lệch ngữ cảnh so với nền, có thể đã làm mô hình học kém ổn định hơn so với tổ hợp augmentation đơn giản ở `thu3` (cần thử tách từng phép riêng nếu muốn kiểm chứng).

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 49.1 | 63.9 | 34.4 | 52.1 | 82.0 | 68.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.5 | 39.1 | 27.9 | 25.0 | 83.3 | 95.5 |
| thu3 | 60+100+0 | 400 | 480 | 10 | 64.8 | 67.2 | 62.4 | 60.0 | 76.4 | 99.8 |
| thu4 | 60+100+100 | 400 | 480 | 10 | 61.6 | 67.6 | 55.7 | 52.1 | 76.8 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 60.8 | 68.3 | 53.2 | 52.1 | 84.9 | 99.7 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.5 | 67.4 | 49.5 | 51.4 | 82.8 | 99.8 |

- **Cấu hình đã chọn**: `thu3` (`real: 2`, `synth.count: 100`, augmentation đơn giản `fliplr`, `hsv_*`, `scale`).
- **Chênh lệch AP50 so với `real_only`**: tăng **+15.7 điểm AP50** trên ảnh thật (từ 49.1 lên 64.8), đặc biệt lớp `person` tăng mạnh từ 34.4 lên 62.4.
- **Giới hạn của bằng chứng**: Tất cả các cấu hình đều được so sánh và chọn lọc trên cùng một tập 24 ảnh thật (`test_real`). Do số lượng ảnh kiểm thử nhỏ và việc tinh chỉnh cấu hình dựa lặp đi lặp lại trên chính tập này, kết quả có nguy cơ overfit vào đặc trưng riêng của 24 ảnh `test_real` và có thể chênh lệch vài điểm khi đánh giá trên một tập ảnh thật độc lập khác hoặc khi đổi random seed.
