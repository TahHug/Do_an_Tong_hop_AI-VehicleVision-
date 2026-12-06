# Đánh giá hệ thống VehicleVision

Tài liệu mô tả dữ liệu, ground truth, chỉ số đánh giá, cách chạy lại và kết quả đánh giá độ chính xác đếm. Thiết kế hệ thống: [DESIGN.md](DESIGN.md).

## 1. Mục tiêu đánh giá

Đánh giá độ chính xác của hệ thống khi đếm lượt phương tiện vượt vạch: với cấu hình mặc định (YOLO26n pretrained, ByteTrack, `conf=0.35`), số lượt hệ thống đếm được sai lệch bao nhiêu so với số lượt đếm thủ công (ground truth), trên tổng số và trên từng loại xe.

Tập đánh giá gồm ba video, nên kết quả mang tính mô tả: sai số được báo cáo trên chính các video này, không khái quát cho mọi camera và không dùng kiểm định thống kê.

## 2. Dữ liệu

**Tiêu chí chọn video:**
- Video giao thông ghi sẵn (MP4 hoặc AVI) từ bộ dữ liệu công khai có giấy phép rõ ràng.
- Camera cố định, góc nhìn ổn định, không chuyển cảnh; đường giao thông thực tế, đủ sáng.
- Có phương tiện thuộc các lớp `car`, `motorcycle`, `bus`, `truck`; xác định được một đoạn vạch đếm phù hợp.
- Video gốc, chưa bị vẽ khung bao, ID hay kết quả nhận diện.
- Điều kiện từ đơn giản đến vừa phải; điều kiện cực đoan (camera rung mạnh, trời tối, mưa lớn, ùn tắc phức tạp) nằm ngoài phạm vi đánh giá.

**Tổ chức dữ liệu:**
- **Video phát triển:** dùng để xây dựng, kiểm tra từng chức năng và chọn tham số (`conf`, `agnostic_nms`, `margin_px`, `max_gap_frames`).
- **Video đánh giá:** video độc lập, chỉ dùng để đánh giá, không dùng để chọn tham số. Mô hình chỉ được chạy lên các video này sau khi vạch đếm và ground truth đã cố định.
- Một video chỉ thuộc một nhóm.

**Dữ liệu sử dụng:**

| Video | Nhóm | Nguồn | Thông số |
| --- | --- | --- | --- |
| `dev/day.mp4` | Phát triển | Highway Vehicle Surveillance Dataset (điều kiện nắng) | 3840×2160, 30,17 FPS, 149 khung (4,9 s), camera cố định trên cao tốc |
| `dev/rain.mp4` | Phát triển | Highway Vehicle Surveillance Dataset (điều kiện mưa) | 704×432, 30,13 FPS, 194 khung (6,4 s), camera cố định trên cao tốc, mặt đường ướt |
| `dev/1.avi` | Phát triển | MoVITS (Videos 1, camera 1) | 2456×2054, 25 FPS, 5.589 khung (223,6 s), camera trên cao nhìn xuống nút giao, xe đi nhiều hướng; camera bắt đầu xoay từ khoảng khung 1955, chỉ khung 1–1950 có góc nhìn cố định |
| `eval/movits_3.avi` | Đánh giá | MoVITS (Videos 3, camera 1) | 2456×2054, 25 FPS, 2.182 khung (87,3 s), camera cố định trên cao, đường thẳng nhiều làn dẫn vào vòng xuyến |
| `eval/oran_back.mp4` | Đánh giá | Vehicles traffic recordings (BackVehcilesTraffic720p) | 1280×720, 25 FPS, 3.336 khung (133,4 s), camera cố định trên cầu vượt nhìn theo chiều xe chạy, đường nhiều làn có xe buýt |
| `eval/oran_twoway.mp4` | Đánh giá | Vehicles traffic recordings (TwoWayTraffic720p) | 1280×720, 25 FPS, 3.024 khung (121,0 s), camera cố định trên cao, đường hai chiều ngăn bởi dải phân cách có cột đèn; camera dịch khoảng 20 px trong 10 giây đầu rồi đứng yên |

**Nguồn dữ liệu:**

1. **Highway Vehicle Surveillance Dataset:** H. Sadoghi Yazdi, Ferdowsi University of Mashhad; Mendeley Data, phiên bản 1, 2025; DOI [10.17632/zdgmdg7p25.1](https://data.mendeley.com/datasets/zdgmdg7p25/1); giấy phép CC BY 4.0. Bộ dữ liệu gồm video ở điều kiện nắng, đêm, mưa cùng kết quả xử lý của tác giả (khung bao, ID); kết quả xử lý này không được dùng làm ground truth.
2. **The Moroccan Video Intelligent Transport System dataset for vehicle detection (MoVITS):** H. Derrouz, H. Ait Abdelali; Mendeley Data, phiên bản 2, 2021; DOI [10.17632/5jcg5vfx58.2](https://data.mendeley.com/datasets/5jcg5vfx58/2); giấy phép CC BY 4.0. Bộ dữ liệu gồm video giao thông tại Maroc thu bằng hệ thống camera stereo, kèm nhãn khung bao phương tiện; nhãn này không được dùng làm ground truth đếm.
3. **Vehicles traffic recordings dataset on public road:** M. A. Benallal, Université des Sciences et de la Technologie d'Oran Mohamed Boudiaf; Mendeley Data, phiên bản 1, 2021; DOI [10.17632/8k86t83wy5.1](https://data.mendeley.com/datasets/8k86t83wy5/1); giấy phép CC BY 4.0. Bộ dữ liệu gồm video giao thông trên một tuyến đường công cộng tại Oran (Algeria), độ phân giải 1080p và 720p, cùng các khung hình trích xuất.

**Lưu trữ:** video đầu vào không có trong repository và được xử lý trên máy cục bộ: video phát triển nằm trong `data/videos/dev/`, video đánh giá trong `data/videos/eval/`.

## 3. Ground truth

**Vạch đếm và đoạn đếm.** Mỗi video đánh giá có một đoạn vạch cắt ngang một chiều đường và một khoảng khung được đếm:

| Video | Vạch `X1 Y1 X2 Y2` (pixel video gốc) | Phần đường được đếm | Khung được đếm |
| --- | --- | --- | --- |
| `movits_3` | `970 840 1610 840` | Các làn bên phải vạch kẻ đôi, phía trên vạch qua đường | 1–2182 (cả video) |
| `oran_back` | `465 400 985 400` | Đường bên phải (ba làn, xe chạy ra xa camera) | 1–3336 (cả video) |
| `oran_twoway` | `745 350 1260 350` | Đường bên phải dải phân cách | 251–3024 (bỏ 10 giây đầu khi camera còn dịch) |

Vạch được đặt ở nơi phương tiện đủ lớn, không bị che, không có xe dừng chờ trên vạch, và không có xe đè vạch ở khung đầu của đoạn đếm.

**Định nghĩa vượt vạch:** giống hệ thống ([DESIGN.md](DESIGN.md), mục 4): một phương tiện được tính khi điểm tham chiếu (trung điểm cạnh dưới, nơi bánh xe chạm mặt đường) đi qua đoạn vạch trong khoảng khung được đếm. Lượt vượt từ hai phía được cộng chung.

**Quy tắc phân loại:**

| Lớp | Phương tiện |
| --- | --- |
| `car` | Xe con, SUV, MPV, xe van nhỏ chở người (cửa sau có kính) |
| `motorcycle` | Xe máy |
| `bus` | Xe buýt, minibus chở khách |
| `truck` | Xe chở hàng: xe tải, xe van thùng kín không có cửa sổ, xe bán tải |

Xe đạp và người đi bộ không thuộc bốn lớp nên không được tính.

**Cách đếm:** mỗi video được đếm thủ công một lần trên bản sao có vẽ sẵn vạch và số khung (chỉ vẽ thêm, không chạy mô hình), phát chậm và tua từng khung ở các trường hợp sát vạch. Kết quả ghi vào `data/ground_truth/gt_counts.csv`, mỗi video một dòng:

```
video,frame_start,frame_end,car,motorcycle,bus,truck,ghi_chu
```

**Trường hợp mơ hồ:**
- Phương tiện đè lên vạch ở khung cuối nhưng cạnh dưới chưa qua vạch: không tính.
- Xe đạp đi qua vạch (một trường hợp ở `oran_back`): không tính.
- Xe van nhỏ không phân biệt được cửa sau có kính hay không: tính `car`.

## 4. Chỉ số đánh giá

Với mỗi đơn vị `i`: `G_i` là số lượt theo ground truth, `P_i` là số lượt hệ thống đếm trong cùng khoảng khung (đọc từ `events.csv`), `e_i = P_i − G_i` (dương: đếm thừa, âm: đếm thiếu). Đơn vị chính là tổng của từng video; đơn vị phụ là cặp `(video, lớp)`.

| Chỉ số | Công thức | Ý nghĩa |
| --- | --- | --- |
| Sai số | `e = P − G` | Số xe đếm thừa (dương) hoặc thiếu (âm) của một đơn vị. |
| Sai số % | `100 · (P − G) / G` | Sai số tương đối của một đơn vị; không tính khi `G = 0`. |
| MAE | `(1/N) · Σ abs(P_i − G_i)` | Sai số tuyệt đối trung bình (đơn vị: xe). |
| MBE | `(1/N) · Σ (P_i − G_i)` | Xu hướng đếm thừa (dương) hay đếm thiếu (âm). |
| MAPE | `(100/N⁺) · Σ abs(P_i − G_i) / G_i`, trên các đơn vị có `G_i > 0` | Sai số tương đối trung bình; đơn vị có `G = 0` không được tính, số đơn vị hợp lệ `N⁺` được báo cáo kèm. |

Tổng số đúng có thể là kết quả của lỗi thừa và lỗi thiếu bù trừ nhau. Kết quả theo lớp giúp phát hiện một phần các trường hợp này (ví dụ phương tiện được đếm đúng nhưng sai loại).

## 5. Cấu hình và cách chạy lại

**Cấu hình:** `yolo26n.pt`; lớp COCO 2, 3, 5, 7; `conf=0.35`; ByteTrack với `bytetrack.yaml` của Ultralytics 8.4.182, trong đó `track_high_thresh` và `new_track_thresh` bằng `conf`, bộ phát hiện lọc ở `track_low_thresh=0.1` ([DESIGN.md](DESIGN.md), mục 3); `imgsz=640`; `agnostic_nms=True`; `margin_px=5`; `max_gap_frames=30`; GPU CUDA (RTX 3050 Ti Laptop, 4 GB). Phiên bản thư viện và tọa độ vạch của mỗi lần chạy được ghi trong `counts.json`.

**Chạy hệ thống trên ba video đánh giá:**

```powershell
.\.venv\Scripts\python.exe main.py --video data\videos\eval\movits_3.avi --line 970 840 1610 840
.\.venv\Scripts\python.exe main.py --video data\videos\eval\oran_back.mp4 --line 465 400 985 400
.\.venv\Scripts\python.exe main.py --video data\videos\eval\oran_twoway.mp4 --line 745 350 1260 350
```

Mỗi lệnh xử lý toàn bộ video và ghi kết quả vào `outputs/<tên video>/`. `counts.json` và `events.csv` của mỗi video được chép sang `results/baseline/<tên video>/`.

**Tính chỉ số:**

```powershell
.\.venv\Scripts\python.exe evaluate.py results\baseline
```

`evaluate.py` đọc `data/ground_truth/gt_counts.csv`, chỉ lấy các sự kiện trong `events.csv` có `frame` nằm trong khoảng khung được đếm, rồi ghi:
- `results/metrics.csv`: mỗi video một dòng tổng (`class = all`) và một dòng cho mỗi lớp, gồm `G`, `P`, `error`, `error_pct`.
- `results/summary.csv`: `N`, `MAE`, `MBE`, `MAPE_pct`, `N_valid` theo hai đơn vị `video` và `video_class`.

## 6. Kết quả

**Theo video:**

| Video | G | P | e = P − G | Sai số % |
| --- | --- | --- | --- | --- |
| `movits_3` | 24 | 21 | −3 | −12,5 % |
| `oran_back` | 68 | 68 | 0 | 0,0 % |
| `oran_twoway` | 52 | 50 | −2 | −3,8 % |
| **Tổng** | **144** | **139** | **−5** | **−3,5 %** |

Trên ba video: MAE = 1,67 xe, MBE = −1,67 xe, MAPE = 5,4 % (N⁺ = 3). Sai số nằm trong khoảng 0 % đến −12,5 %; hệ thống có xu hướng đếm thiếu.

**Theo video và lớp:**

| Video | car (G / P) | motorcycle (G / P) | bus (G / P) | truck (G / P) |
| --- | --- | --- | --- | --- |
| `movits_3` | 20 / 20 | 3 / 0 | 0 / 0 | 1 / 1 |
| `oran_back` | 56 / 61 | 0 / 0 | 4 / 1 | 8 / 6 |
| `oran_twoway` | 48 / 46 | 2 / 2 | 2 / 1 | 0 / 1 |
| **Tổng** | **124 / 127** | **5 / 2** | **6 / 2** | **9 / 8** |

Theo cặp `(video, lớp)`: MAE = 1,42 xe, MBE = −0,42 xe, MAPE = 29,2 % (N⁺ = 9 trên 12 cặp).

**Nhận xét:**
- **Đếm thiếu xe máy ở `movits_3`:** cả ba xe máy vượt vạch đều không được đếm, trong khi số `car` và `truck` khớp ground truth. `tracks.csv` của video này không có track nào thuộc lớp `motorcycle`: mô hình không phát hiện được xe máy nhỏ, ở xa và trong vùng tối của khung hình.
- **Tổng đúng nhưng sai loại ở `oran_back`:** tổng số khớp ground truth, nhưng hệ thống đếm thừa 5 `car` và thiếu 3 `bus`, 2 `truck`. Nhiều khả năng minibus và xe van chở hàng bị mô hình xếp vào `car` (ground truth chỉ ghi tổng theo lớp nên không xác định được từng xe); COCO không có lớp riêng cho các loại xe này nên ranh giới giữa `car`, `bus` và `truck` của mô hình khác quy tắc phân loại của ground truth.
- **`oran_twoway`:** thiếu 2 `car`, 1 `bus` và thừa 1 `truck`, có thể do một xe buýt bị xếp thành `truck`.
- Sai số theo lớp lớn hơn nhiều so với sai số tổng: hệ thống phù hợp để đếm tổng lưu lượng hơn là thống kê chính xác theo loại xe.

Video `oran_twoway` có 2 lượt vượt vạch trước khung 251; các lượt này nằm ngoài đoạn đếm nên không được tính, do đó `grand_total` trong `counts.json` (52) lớn hơn `P` (50).

## 7. Giới hạn

- Tập đánh giá gồm ba video với 144 lượt vượt vạch, nên kết luận mang tính chỉ báo.
- Góc camera, độ phân giải, mức nén và điều kiện ghi hình của video phụ thuộc vào nguồn dữ liệu; kết quả chỉ phản ánh các video đã chọn. Video đánh giá có rất ít xe máy (5 lượt) và xe buýt (6 lượt).
- Ground truth do một người đếm một lần, không có lần đếm thứ hai để đo độ tin cậy; ground truth chỉ ghi tổng theo lớp, nên không ghép được từng sự kiện và không tách hết được các lỗi thừa, thiếu bù trừ nhau.
- Phân loại xe van, minibus, xe bán tải phụ thuộc quy tắc ở mục 3 và có trường hợp không phân biệt được trên video.
- Mô hình pretrained trên COCO không được huấn luyện riêng cho camera giao thông; phương tiện nhỏ, ở xa, thiếu sáng hoặc bị che dễ bị bỏ sót.
- YOLO26n đoán lớp riêng cho từng khung hình nên lớp của một phương tiện có thể thay đổi qua các khung. `agnostic_nms=True` giảm khung bao trùng khác lớp nhưng không bảo đảm loại hết; một phương tiện vẫn có thể có hai ID.
- Đếm theo ID chịu ảnh hưởng của lỗi tracking: phương tiện bị gán hai ID có thể bị đếm hai lần, hai phương tiện chung ID bị đếm thiếu.
- Tốc độ xử lý không nằm trong phạm vi đánh giá; FPS do `main.py` in ra chỉ để tham khảo.
