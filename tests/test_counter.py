"""Unit test cho logic đếm trong counter.py (docs/DESIGN.md, mục 4).

Dùng chuỗi tọa độ tổng hợp, không cần mô hình hay GPU. Chạy: python -m pytest tests
Vạch mẫu nằm ngang từ (0, 100) đến (200, 100); với vạch này, khoảng cách có dấu d(p) = y - 100,
nên y > 105 là một phía, y < 95 là phía còn lại, 95 <= y <= 105 là vùng đệm (margin_px = 5).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from counter import LineCounter, majority_class  # noqa: E402

CLASSES = ["car", "motorcycle", "bus", "truck"]


def make_counter(**kwargs):
    return LineCounter((0, 100), (200, 100), **kwargs)


def run_path(counter, track_id, points, class_name="car", start_frame=1):
    """Cho một track đi qua các điểm, mỗi điểm một khung liên tiếp."""
    for i, point in enumerate(points):
        frame = start_frame + i
        counter.update(frame, (frame - 1) / 25, [(track_id, class_name, point)])


# 1. Vượt theo hai chiều, cộng chung một tổng
def test_cross_both_directions_counted_together():
    counter = make_counter()
    run_path(counter, 1, [(100, 80), (100, 90), (100, 110), (100, 120)])
    run_path(counter, 2, [(50, 120), (50, 110), (50, 90)], class_name="bus", start_frame=5)
    assert counter.events == [
        {"frame": 3, "time_s": 2 / 25, "track_id": 1, "class": "car"},
        {"frame": 7, "time_s": 6 / 25, "track_id": 2, "class": "bus"},
    ]
    assert counter.recrossings == 0


def test_diagonal_line():
    counter = LineCounter((0, 0), (100, 100))
    run_path(counter, 1, [(70, 30), (50, 50), (30, 70)])
    assert len(counter.events) == 1
    assert counter.events[0]["frame"] == 3


# 2. Không tới vạch
def test_not_reaching_line():
    counter = make_counter()
    run_path(counter, 1, [(100, 40), (100, 60), (100, 80), (100, 90)])
    assert counter.events == []


# 3. Chạm vạch (vào vùng đệm) rồi quay lại phía cũ
def test_touch_line_and_go_back():
    counter = make_counter()
    run_path(counter, 1, [(100, 80), (100, 98), (100, 104), (100, 97), (100, 80)])
    assert counter.events == []


# 4. Dao động trong vùng đệm rồi mới qua hẳn: đếm một lần, ở khung ra khỏi vùng đệm
def test_jitter_inside_margin_then_cross():
    counter = make_counter()
    run_path(counter, 1, [(100, 90), (100, 96), (100, 104), (100, 97), (100, 103), (100, 112)])
    assert len(counter.events) == 1
    assert counter.events[0]["frame"] == 6


# 5. Đi vòng qua đầu mút: không đếm; đi qua đúng đầu mút: vẫn đếm
def test_pass_beyond_endpoint_not_counted():
    counter = make_counter()
    run_path(counter, 1, [(250, 80), (250, 120)])
    run_path(counter, 2, [(-30, 80), (-30, 120)], start_frame=3)
    assert counter.events == []


def test_pass_exactly_through_endpoint_counted():
    counter = make_counter()
    run_path(counter, 1, [(200, 80), (200, 120)])
    assert len(counter.events) == 1


# 6. Vượt rồi quay lại: một sự kiện, các lần sau ghi vào recrossings
def test_cross_then_come_back():
    counter = make_counter()
    run_path(counter, 1, [(100, 80), (100, 120), (100, 80), (100, 120)])
    assert len(counter.events) == 1
    assert counter.recrossings == 2


# 7. Mất track ngắn và dài hơn max_gap_frames
def test_short_gap_still_counted():
    counter = make_counter(max_gap_frames=30)
    counter.update(1, 0.0, [(1, "car", (100, 80))])
    counter.update(32, 1.24, [(1, "car", (100, 120))])  # vắng 30 khung (2..31)
    assert len(counter.events) == 1
    assert counter.events[0]["frame"] == 32


def test_long_gap_not_counted():
    counter = make_counter(max_gap_frames=30)
    counter.update(1, 0.0, [(1, "car", (100, 80))])
    counter.update(33, 1.28, [(1, "car", (100, 120))])  # vắng 31 khung (2..32)
    assert counter.events == []


def test_counted_id_not_counted_again_after_long_gap():
    counter = make_counter(max_gap_frames=30)
    run_path(counter, 1, [(100, 80), (100, 120)])
    counter.update(100, 3.96, [(1, "car", (100, 120))])
    counter.update(101, 4.0, [(1, "car", (100, 80))])
    assert len(counter.events) == 1
    assert counter.recrossings == 1


# 8. Đổi ID trước vạch: ID mới đi qua vạch, đếm đúng một lần
def test_id_switch_before_line():
    counter = make_counter()
    run_path(counter, 1, [(100, 40), (100, 60)])
    run_path(counter, 2, [(100, 75), (100, 85), (100, 115)], start_frame=3)
    assert [e["track_id"] for e in counter.events] == [2]


# 9. Đổi ID đúng lúc vượt vạch: giới hạn đã biết, lượt vượt bị bỏ sót
def test_id_switch_at_crossing_is_missed():
    counter = make_counter()
    run_path(counter, 1, [(100, 70), (100, 85)])
    run_path(counter, 2, [(100, 115), (100, 130)], start_frame=3)
    assert counter.events == []


# 10. Đổi lớp: lấy lớp đa số, hòa thì lấy lớp gần nhất
def test_class_is_majority_of_history():
    counter = make_counter()
    for frame, (class_name, y) in enumerate([("car", 70), ("truck", 80), ("car", 90), ("truck", 120)], start=1):
        counter.update(frame, 0.0, [(1, class_name, (100, y))])
    # Lịch sử car, truck, car, truck: hòa 2-2, lớp gần nhất là truck
    assert counter.events[0]["class"] == "truck"


def test_majority_class():
    assert majority_class(["car", "truck", "car"]) == "car"
    assert majority_class(["truck", "car"]) == "car"
    assert majority_class(["bus"]) == "bus"


# 11. Nhiều phương tiện trong cùng khung; khung không có track
def test_many_vehicles_same_frame():
    counter = make_counter()
    counter.update(1, 0.0, [(1, "car", (20, 80)), (2, "motorcycle", (60, 120)), (3, "bus", (150, 80))])
    counter.update(2, 0.04, [])
    new = counter.update(3, 0.08, [(1, "car", (20, 120)), (2, "motorcycle", (60, 80)), (3, "bus", (150, 90))])
    assert [(e["track_id"], e["class"]) for e in new] == [(1, "car"), (2, "motorcycle")]


# 12. Tham số không hợp lệ
@pytest.mark.parametrize("kwargs", [
    {"a": (10, 10), "b": (10, 10)},
    {"a": (0, 0), "b": (1, 0), "margin_px": -1},
    {"a": (0, 0), "b": (1, 0), "max_gap_frames": -1},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        LineCounter(**kwargs)


# 13. Nhất quán đầu ra: update() trả về đúng sự kiện mới, tổng theo lớp bằng số sự kiện
def test_output_consistency():
    counter = make_counter()
    returned = []
    paths = {1: ("car", 30), 2: ("truck", 60), 3: ("car", 90), 4: ("bus", 250)}  # ID 4 đi ngoài vạch
    for frame, y in enumerate([80, 120], start=1):
        tracks = [(tid, cls, (x, y)) for tid, (cls, x) in paths.items()]
        returned += counter.update(frame, 0.0, tracks)
    assert returned == counter.events
    by_class = counter.counts_by_class(CLASSES)
    assert by_class == {"car": 2, "motorcycle": 0, "bus": 0, "truck": 1}
    assert sum(by_class.values()) == len(counter.events) == 3
