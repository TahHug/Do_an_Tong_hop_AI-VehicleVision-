"""VehicleVision: đếm lượt phương tiện vượt một đoạn vạch hữu hạn.

Logic đếm thuần Python, không phụ thuộc YOLO hay OpenCV, nên kiểm thử được bằng chuỗi tọa độ tổng hợp.
Thuật toán: docs/DESIGN.md, mục 4.

Mỗi khung hình, main.py gọi LineCounter.update() với danh sách (track_id, lớp, điểm tham chiếu).
Một track ID được đếm tối đa một lần; lượt vượt từ hai phía của vạch được cộng chung một tổng.
"""

import math
from collections import Counter


def cross(u, v):
    """Tích có hướng 2D của hai vector u, v: dương nếu v nằm bên trái u, âm nếu bên phải."""
    return u[0] * v[1] - u[1] * v[0]


def majority_class(history):
    """Lớp xuất hiện nhiều nhất trong lịch sử; nếu bằng nhau, lấy lớp xuất hiện gần nhất."""
    counts = Counter(history)
    best = max(counts.values())
    for class_name in reversed(history):
        if counts[class_name] == best:
            return class_name


class LineCounter:
    """Đếm lượt vượt đoạn vạch a-b theo track ID."""

    def __init__(self, a, b, margin_px=5.0, max_gap_frames=30):
        self.a = (float(a[0]), float(a[1]))
        self.b = (float(b[0]), float(b[1]))
        self.length = math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])
        if self.length == 0:
            raise ValueError(f"Vạch đếm suy biến: hai đầu mút trùng nhau {self.a}")
        if margin_px < 0:
            raise ValueError(f"margin_px phải >= 0, nhận được {margin_px}")
        if max_gap_frames < 0:
            raise ValueError(f"max_gap_frames phải >= 0, nhận được {max_gap_frames}")
        self.margin_px = float(margin_px)
        self.max_gap_frames = int(max_gap_frames)

        self.events = []  # mỗi phần tử: {"frame", "time_s", "track_id", "class"}
        self.recrossings = 0  # lần vượt lại của ID đã đếm, không cộng vào tổng
        self._states = {}  # track_id -> trạng thái của ID đó

    def signed_distance(self, p):
        """Khoảng cách có dấu từ điểm p tới đường thẳng qua a, b."""
        ab = (self.b[0] - self.a[0], self.b[1] - self.a[1])
        ap = (p[0] - self.a[0], p[1] - self.a[1])
        return cross(ab, ap) / self.length

    def side(self, p):
        """+1 hoặc -1 theo phía của vạch; 0 nếu p nằm trong vùng đệm margin_px."""
        d = self.signed_distance(p)
        if d > self.margin_px:
            return 1
        if d < -self.margin_px:
            return -1
        return 0

    def segment_crosses_line(self, p, q):
        """Đoạn di chuyển p -> q có cắt đoạn vạch hữu hạn a-b không.

        Chỉ gọi khi p và q đã nằm ở hai phía khác nhau của đường thẳng ab. Khi đó hai đoạn cắt nhau
        khi và chỉ khi a và b không cùng phía của đường thẳng pq (tích có hướng trái dấu hoặc bằng 0).
        Nếu a, b cùng phía thì phương tiện đi vòng qua đầu mút vạch và không được đếm.
        """
        pq = (q[0] - p[0], q[1] - p[1])
        side_a = cross(pq, (self.a[0] - p[0], self.a[1] - p[1]))
        side_b = cross(pq, (self.b[0] - p[0], self.b[1] - p[1]))
        return side_a * side_b <= 0

    def update(self, frame, time_s, tracks):
        """Cập nhật với các track của một khung hình; trả về danh sách sự kiện mới.

        tracks: danh sách (track_id, tên lớp, (x, y) điểm tham chiếu).
        """
        new_events = []
        for track_id, class_name, point in tracks:
            state = self._states.get(track_id)
            if state is None:
                state = {"last_side": None, "last_point": None, "last_frame": frame,
                         "counted": False, "classes": []}
                self._states[track_id] = state
            elif frame - state["last_frame"] - 1 > self.max_gap_frames:
                # Vắng quá lâu: quên vị trí cũ, nhưng giữ cờ đã đếm và lịch sử lớp để ID không bị đếm hai lần.
                state["last_side"] = None
                state["last_point"] = None
            state["last_frame"] = frame
            state["classes"].append(class_name)

            side = self.side(point)
            if side == 0:
                continue  # trong vùng đệm: giữ nguyên trạng thái phía

            if state["last_side"] is not None and side != state["last_side"]:
                if self.segment_crosses_line(state["last_point"], point):
                    if state["counted"]:
                        self.recrossings += 1
                    else:
                        state["counted"] = True
                        event = {"frame": frame, "time_s": time_s, "track_id": track_id,
                                 "class": majority_class(state["classes"])}
                        self.events.append(event)
                        new_events.append(event)
            state["last_side"] = side
            state["last_point"] = point
        return new_events

    def counts_by_class(self, class_names):
        """Số lượt đếm theo từng lớp trong class_names, tổng hợp từ danh sách sự kiện."""
        counts = {name: 0 for name in class_names}
        for event in self.events:
            counts[event["class"]] += 1
        return counts
