"""VehicleVision: so sánh số đếm của hệ thống với ground truth đếm thủ công.

Ground truth (data/ground_truth/gt_counts.csv) ghi cho mỗi video đoạn khung được đếm và số lượt
vượt vạch theo lớp. Mỗi thư mục lần chạy chứa một thư mục con cho mỗi video (tên trùng cột `video`),
trong đó có events.csv do main.py tạo. Chỉ các sự kiện có frame nằm trong đoạn đếm được tính.
Chỉ số: docs/EVALUATION.md, mục 4.

Ví dụ (PowerShell, trong thư mục dự án):
    .\\.venv\\Scripts\\python.exe evaluate.py results\\baseline
"""

import argparse
import csv
import sys
from pathlib import Path

CLASSES = ["car", "motorcycle", "bus", "truck"]
METRIC_COLUMNS = ["run", "video", "class", "G", "P", "error", "error_pct"]
SUMMARY_COLUMNS = ["run", "unit", "N", "MAE", "MBE", "MAPE_pct", "N_valid"]


def load_gt(path):
    """Đọc gt_counts.csv -> {video: {"start": int, "end": int, "counts": {lớp: int}}}."""
    gt = {}
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            start, end = int(row["frame_start"]), int(row["frame_end"])
            if start > end:
                raise ValueError(f"{row['video']}: frame_start > frame_end")
            gt[row["video"]] = {
                "start": start,
                "end": end,
                "counts": {name: int(row[name] or 0) for name in CLASSES},
            }
    return gt


def count_events(events_path, start, end):
    """Đếm sự kiện của hệ thống theo lớp, chỉ lấy frame trong [start, end]."""
    counts = {name: 0 for name in CLASSES}
    with open(events_path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if start <= int(row["frame"]) <= end:
                counts[row["class"]] += 1
    return counts


def error_metrics(pairs):
    """MAE, MBE trên mọi cặp (G, P); MAPE (%) chỉ trên cặp có G > 0, kèm số cặp hợp lệ."""
    n = len(pairs)
    mae = sum(abs(p - g) for g, p in pairs) / n
    mbe = sum(p - g for g, p in pairs) / n
    valid = [(g, p) for g, p in pairs if g > 0]
    mape = 100 * sum(abs(p - g) / g for g, p in valid) / len(valid) if valid else None
    return {"N": n, "MAE": mae, "MBE": mbe, "MAPE_pct": mape, "N_valid": len(valid)}


def evaluate_run(run_dir, gt):
    """Trả về các dòng của metrics.csv cho một lần chạy: mỗi video một dòng "all" và một dòng mỗi lớp."""
    rows = []
    for video, item in gt.items():
        events_path = Path(run_dir) / video / "events.csv"
        if not events_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy {events_path}")
        predicted = count_events(events_path, item["start"], item["end"])
        truth = item["counts"]
        pairs = [("all", sum(truth.values()), sum(predicted.values()))]
        pairs += [(name, truth[name], predicted[name]) for name in CLASSES]
        for class_name, g, p in pairs:
            rows.append({
                "run": str(run_dir), "video": video, "class": class_name, "G": g, "P": p,
                "error": p - g, "error_pct": round(100 * (p - g) / g, 1) if g > 0 else "",
            })
    return rows


def summarize(run_dir, rows):
    """Chỉ số tổng hợp của một lần chạy, theo hai đơn vị: tổng mỗi video và cặp (video, lớp)."""
    summary = []
    for unit, selected in [("video", [r for r in rows if r["class"] == "all"]),
                           ("video_class", [r for r in rows if r["class"] != "all"])]:
        metrics = error_metrics([(r["G"], r["P"]) for r in selected])
        summary.append({
            "run": str(run_dir), "unit": unit, "N": metrics["N"],
            "MAE": round(metrics["MAE"], 2), "MBE": round(metrics["MBE"], 2),
            "MAPE_pct": "" if metrics["MAPE_pct"] is None else round(metrics["MAPE_pct"], 1),
            "N_valid": metrics["N_valid"],
        })
    return summary


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="So sánh số đếm của hệ thống với ground truth.")
    parser.add_argument("runs", nargs="+", help="thư mục lần chạy, mỗi video một thư mục con có events.csv")
    parser.add_argument("--gt", default="data/ground_truth/gt_counts.csv", help="tệp ground truth")
    parser.add_argument("--output-dir", default="results", help="nơi ghi metrics.csv và summary.csv")
    args = parser.parse_args()

    gt = load_gt(args.gt)
    all_rows, all_summary = [], []
    for run_dir in args.runs:
        rows = evaluate_run(run_dir, gt)
        summary = summarize(run_dir, rows)
        all_rows += rows
        all_summary += summary

        print(f"\n{run_dir}")
        for row in rows:
            if row["class"] == "all":
                print(f"  {row['video']:<14} G={row['G']:<4} P={row['P']:<4} e={row['error']:+d}"
                      f"  ({row['error_pct']}%)")
        for item in summary:
            print(f"  [{item['unit']}] N={item['N']} MAE={item['MAE']} MBE={item['MBE']} "
                  f"MAPE={item['MAPE_pct']}% (N hợp lệ={item['N_valid']})")

    output_dir = Path(args.output_dir)
    write_csv(output_dir / "metrics.csv", METRIC_COLUMNS, all_rows)
    write_csv(output_dir / "summary.csv", SUMMARY_COLUMNS, all_summary)
    print(f"\nĐã ghi {output_dir / 'metrics.csv'} và {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
