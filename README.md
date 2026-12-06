# VehicleVision

Hệ thống phát hiện, theo dõi và đếm phương tiện giao thông trong video, sử dụng YOLO26, ByteTrack và OpenCV.

## Giới thiệu

VehicleVision nhận một video giao thông ghi sẵn từ camera cố định và một đoạn vạch đếm do người dùng xác định. Hệ thống phát hiện bốn loại phương tiện (`car`, `motorcycle`, `bus`, `truck`), gán ID cho từng phương tiện qua các khung hình và đếm số lượt phương tiện vượt qua vạch theo từng loại. Kết quả gồm video có chú thích và các tệp thống kê, được đánh giá bằng cách so sánh với số đếm thủ công.

Đây là đồ án tổng hợp học phần Trí tuệ nhân tạo.

## Tính năng

- Phát hiện và phân loại phương tiện bằng YOLO26n pretrained trên COCO.
- Theo dõi nhiều đối tượng bằng ByteTrack, mỗi phương tiện có một ID.
- Đếm lượt vượt một đoạn vạch ảo hữu hạn, mỗi ID tối đa một lần, thống kê theo loại xe.
- Xuất video có chú thích, `tracks.csv`, `events.csv`, `counts.json`.
- Đánh giá sai số đếm so với số đếm thủ công (MAE, MBE, MAPE), trên tổng số và theo loại xe.

## Roadmap

- [x] Phát hiện phương tiện trên ảnh
- [x] Phát hiện phương tiện trên video
- [x] Theo dõi phương tiện (ByteTrack)
- [x] Đếm lượt vượt vạch
- [x] Xuất tệp thống kê CSV/JSON
- [x] Kiểm thử logic đếm
- [x] Đánh giá độ chính xác đếm

## Công nghệ

| Thành phần | Phiên bản |
| --- | --- |
| Python | 3.14.0 |
| PyTorch / torchvision | 2.13.0+cu132 / 0.28.0+cu132 |
| Ultralytics (YOLO26, ByteTrack) | 8.4.182 |
| OpenCV (`opencv-python`) | 5.0.0.93 |
| NumPy | 2.5.2 |
| lap (ghép cặp trong ByteTrack) | 0.5.14 |

Môi trường phát triển: Windows 11, NVIDIA RTX 3050 Ti Laptop GPU (4 GB).

## Cấu trúc thư mục

```
VehicleVision/
├── main.py            # chương trình chính: xử lý video
├── counter.py         # logic đếm lượt vượt vạch
├── evaluate.py        # so sánh số đếm với ground truth, tính chỉ số
├── test_yolo.py       # kiểm tra nhanh mô hình trên ảnh mẫu
├── tests/
│   ├── test_counter.py  # unit test cho logic đếm
│   └── test_evaluate.py # unit test cho phần tính chỉ số
├── requirements.txt
├── docs/
│   ├── DESIGN.md      # kiến trúc, quyết định kỹ thuật, thuật toán đếm
│   └── EVALUATION.md  # dữ liệu, chỉ số, thí nghiệm, kết quả
├── data/
│   ├── ground_truth/  # số lượt đếm thủ công
│   └── videos/        # video đầu vào (không lưu trong repository)
│       ├── dev/       # video phát triển
│       └── eval/      # video đánh giá
└── results/
    ├── baseline/      # counts.json, events.csv của từng video đánh giá
    ├── figures/       # ảnh chụp video kết quả
    ├── metrics.csv    # G, P, sai số theo video và theo lớp
    └── summary.csv    # MAE, MBE, MAPE
```

Repository không chứa video đầu vào; video được tải từ nguồn công khai (xem mục Dữ liệu) và xử lý trên máy cục bộ. Kết quả của mỗi lần chạy được ghi vào `outputs/` (không lưu trong repository). Các kết quả dùng trong đánh giá và trình bày được lưu trong `results/`.

## Cài đặt

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PyTorch bản CUDA được cài trước các thư viện còn lại. Trọng số `yolo26n.pt` được đặt ở thư mục gốc của dự án.

## Sử dụng

```powershell
.\.venv\Scripts\python.exe main.py --video data\videos\dev\day.mp4 --line 300 1300 3300 1300
```

Thay đường dẫn trong `--video` bằng bất kỳ video nào trong `data/videos/`, và `--line` bằng tọa độ vạch đếm phù hợp với video đó. Tọa độ tính theo pixel của video gốc (gốc ở góc trên bên trái), có thể đọc từ một khung hình của video bằng phần mềm xem ảnh.

| Tham số | Ý nghĩa | Mặc định |
| --- | --- | --- |
| `--video` | Video đầu vào (MP4, AVI) | bắt buộc |
| `--line X1 Y1 X2 Y2` | Hai đầu mút của đoạn vạch đếm | bắt buộc |
| `--margin-px` | Vùng đệm quanh vạch (pixel) | `5` |
| `--max-gap-frames` | Số khung tối đa một ID được vắng mà vẫn xét vượt vạch | `30` |
| `--model` | Tệp trọng số YOLO | `yolo26n.pt` |
| `--conf` | Ngưỡng confidence để cấp ID mới, trong khoảng (0,1; 1] | `0.35` |
| `--output-dir` | Thư mục kết quả | `outputs\<tên video>` |

Mỗi lần chạy ghi năm tệp vào thư mục kết quả (chạy lại cùng thư mục sẽ ghi đè):

| Tệp | Nội dung |
| --- | --- |
| `tracked.mp4` | Video có khung bao, ID, tên lớp và confidence, điểm tham chiếu, vạch đếm và bộ đếm theo loại xe, giữ nguyên độ phân giải và FPS của video gốc |
| `tracks.csv` | Mỗi dòng là một track trong một khung hình ([docs/DESIGN.md](docs/DESIGN.md), mục 5) |
| `events.csv` | Mỗi dòng là một lượt vượt vạch |
| `counts.json` | Tổng số lượt, số lượt theo loại xe và cấu hình của lần chạy, kể cả tọa độ vạch |
| `tracker.yaml` | Cấu hình ByteTrack của lần chạy |

Chương trình đọc lại video đầu ra để xác nhận đủ số khung. Thông tin in ra gồm thiết bị xử lý (CUDA/CPU), từng lượt vượt vạch, số khung đọc và ghi, thời gian xử lý, FPS, số dòng track, số ID khác nhau và số lượt đếm theo loại xe. Số ID khác nhau không phải số xe đã đếm.

`test_yolo.py` chạy mô hình trên một ảnh mẫu để kiểm tra nhanh môi trường.

So sánh kết quả đếm với ground truth (`data/ground_truth/gt_counts.csv`) và ghi `results/metrics.csv`, `results/summary.csv`; cách chạy đầy đủ trên các video đánh giá ở [docs/EVALUATION.md](docs/EVALUATION.md), mục 5:

```powershell
.\.venv\Scripts\python.exe evaluate.py results\baseline
```

Unit test cho logic đếm và phần tính chỉ số chạy trên dữ liệu tổng hợp, không cần mô hình hay GPU:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

## Dữ liệu

Video đầu vào là video giao thông ghi sẵn, camera cố định, lấy từ các bộ dữ liệu công khai có giấy phép rõ ràng, và không được lưu trong repository. Video được chia thành hai nhóm: video phát triển (`data/videos/dev/`) dùng để xây dựng và chọn tham số, video đánh giá (`data/videos/eval/`) chỉ dùng để đánh giá. Mọi video đều được xử lý bằng cùng lệnh `main.py`. Tiêu chí chọn dữ liệu, danh sách video đã sử dụng, nguồn và giấy phép của từng bộ dữ liệu: [docs/EVALUATION.md](docs/EVALUATION.md).

## Kết quả

Trên ba video đánh giá (144 lượt vượt vạch đếm thủ công), hệ thống đếm được 139 lượt: MAE 1,67 xe mỗi video, MAPE 5,4 %, sai số từng video từ 0 % đến −12,5 %. Sai số theo loại xe lớn hơn (MAPE 29,2 %), do xe máy ở xa bị bỏ sót và một số minibus, xe van chở hàng được đếm thành `car`. Số liệu chi tiết trong `results/baseline/`, `results/metrics.csv`, `results/summary.csv`; phân tích và giới hạn trong [docs/EVALUATION.md](docs/EVALUATION.md).

Ảnh chụp từ video kết quả trên ba video đánh giá: khung bao kèm ID, lớp và confidence; chấm đỏ là điểm tham chiếu; đường vàng là vạch đếm; bảng góc trên bên trái là số lượt đếm theo loại xe tính từ đầu video.

![movits_3](results/figures/movits_3.jpg)
![oran_back](results/figures/oran_back.jpg)
![oran_twoway](results/figures/oran_twoway.jpg)

Ảnh được tạo từ video của bộ dữ liệu MoVITS và Vehicles traffic recordings dataset on public road (CC BY 4.0, xem mục Giấy phép và ghi nguồn).

## Giấy phép và ghi nguồn

| Thành phần | Giấy phép |
| --- | --- |
| [Ultralytics](https://www.ultralytics.com/license) (thư viện và trọng số YOLO26) | AGPL-3.0 |
| [PyTorch](https://pytorch.org) | BSD-3-Clause |
| [OpenCV](https://opencv.org) | Apache 2.0 |
| [NumPy](https://numpy.org) | BSD-3-Clause |
| [lap](https://pypi.org/project/lap/) | BSD-2-Clause |
| [ByteTrack](https://github.com/ifzhang/ByteTrack) (thuật toán; dùng bản cài đặt trong Ultralytics) | MIT |
| [Highway Vehicle Surveillance Dataset](https://data.mendeley.com/datasets/zdgmdg7p25/1) | CC BY 4.0 |
| [Moroccan Video Intelligent Transport System dataset (MoVITS)](https://data.mendeley.com/datasets/5jcg5vfx58/2) | CC BY 4.0 |
| [Vehicles traffic recordings dataset on public road](https://data.mendeley.com/datasets/8k86t83wy5/1) | CC BY 4.0 |

Dự án sử dụng Ultralytics theo giấy phép AGPL-3.0. Mô hình phát hiện và thuật toán theo dõi là thành phần tái sử dụng; thiết kế pipeline, logic đếm, phương pháp và kết quả đánh giá là phần do dự án thực hiện.

## Tài liệu

- [docs/DESIGN.md](docs/DESIGN.md): kiến trúc, quyết định kỹ thuật, thuật toán đếm, định dạng đầu ra.
- [docs/EVALUATION.md](docs/EVALUATION.md): dữ liệu, ground truth, chỉ số đánh giá, kết quả.
