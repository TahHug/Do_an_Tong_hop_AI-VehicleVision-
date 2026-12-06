"""Unit test cho evaluate.py (docs/EVALUATION.md, mục 4).

Dùng tệp CSV nhỏ dựng tay trong thư mục tạm của pytest; không phải số liệu thực nghiệm.
"""

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import count_events, error_metrics, evaluate_run, load_gt, summarize  # noqa: E402


def write_events(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_s", "track_id", "class"])
        writer.writerows(rows)


def write_gt(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["video", "frame_start", "frame_end", "car", "motorcycle", "bus", "truck", "ghi_chu"])
        writer.writerows(rows)


def test_error_metrics_known_values():
    # e = +2, -1, 0  -> MAE = 1, MBE = 1/3; MAPE = (2/10 + 1/5 + 0/4) / 3 = 13,33 %
    result = error_metrics([(10, 12), (5, 4), (4, 4)])
    assert result["MAE"] == pytest.approx(1.0)
    assert result["MBE"] == pytest.approx(1 / 3)
    assert result["MAPE_pct"] == pytest.approx(40 / 3)
    assert result["N_valid"] == 3


def test_mape_skips_zero_ground_truth():
    result = error_metrics([(0, 2), (10, 9)])
    assert result["MAE"] == pytest.approx(1.5)  # đơn vị G = 0 vẫn tính vào MAE
    assert result["MAPE_pct"] == pytest.approx(10.0)
    assert result["N_valid"] == 1


def test_mape_none_when_all_zero():
    assert error_metrics([(0, 0), (0, 1)])["MAPE_pct"] is None


def test_count_events_keeps_only_frames_in_range(tmp_path):
    path = tmp_path / "events.csv"
    write_events(path, [[5, "0.2", 1, "car"], [10, "0.4", 2, "car"], [20, "0.8", 3, "bus"],
                        [21, "0.8", 4, "truck"]])
    counts = count_events(path, 10, 20)  # hai đầu đoạn được tính
    assert counts == {"car": 1, "motorcycle": 0, "bus": 1, "truck": 0}


def test_load_gt_reads_counts_and_blank_as_zero(tmp_path):
    path = tmp_path / "gt.csv"
    write_gt(path, [["v1", 1, 100, 7, "", 1, 2, "xe bị che"]])
    gt = load_gt(path)
    assert gt["v1"] == {"start": 1, "end": 100, "counts": {"car": 7, "motorcycle": 0, "bus": 1, "truck": 2}}


def test_load_gt_rejects_inverted_range(tmp_path):
    path = tmp_path / "gt.csv"
    write_gt(path, [["v1", 50, 10, 1, 0, 0, 0, ""]])
    with pytest.raises(ValueError):
        load_gt(path)


def test_evaluate_run_and_summary(tmp_path):
    gt_path = tmp_path / "gt.csv"
    write_gt(gt_path, [["v1", 1, 100, 2, 0, 1, 0, ""], ["v2", 1, 100, 4, 0, 0, 0, ""]])
    run = tmp_path / "run"
    write_events(run / "v1" / "events.csv", [[3, "0.1", 1, "car"], [4, "0.1", 2, "car"],
                                             [5, "0.2", 3, "car"], [150, "6.0", 4, "bus"]])
    write_events(run / "v2" / "events.csv", [[3, "0.1", 1, "car"], [9, "0.3", 2, "car"]])

    rows = evaluate_run(run, load_gt(gt_path))
    totals = {r["video"]: (r["G"], r["P"], r["error"]) for r in rows if r["class"] == "all"}
    assert totals == {"v1": (3, 3, 0), "v2": (4, 2, -2)}  # v1: bus ở khung 150 nằm ngoài đoạn đếm
    v1_bus = next(r for r in rows if r["video"] == "v1" and r["class"] == "bus")
    assert (v1_bus["G"], v1_bus["P"], v1_bus["error_pct"]) == (1, 0, -100.0)

    video = next(s for s in summarize(run, rows) if s["unit"] == "video")
    assert (video["N"], video["MAE"], video["MBE"], video["MAPE_pct"]) == (2, 1.0, -1.0, 25.0)


def test_missing_events_file_raises(tmp_path):
    gt_path = tmp_path / "gt.csv"
    write_gt(gt_path, [["v1", 1, 10, 1, 0, 0, 0, ""]])
    with pytest.raises(FileNotFoundError):
        evaluate_run(tmp_path / "run", load_gt(gt_path))
