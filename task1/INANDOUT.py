import os
import cv2
from collections import defaultdict
from ultralytics import YOLO

# Simple car IN/OUT counter across a line (no clicks)
# Defaults: uses `Road.mp4`, `yolov8n.pt`, horizontal line at half frame.

MODEL_PATH = "yolov8n.pt"
VIDEO_PATH = "Road.mp4"

# Line settings
ORIENTATION = "horizontal"  # "horizontal" or "vertical"
LINE_POS = None  # None = auto (middle of frame); otherwise int pixel position

# Output settings
DISPLAY = True
SAVE_OUTPUT = True
OUTPUT_PATH = "output.mp4"

# Classes
PERSON_CLASS = 0
CAR_CLASS = 2

BOX_COLOR = (0, 255, 0)  # green for boxes
PERSON_COLOR = (255, 160, 0)  # orange for person label
CAR_COLOR = (0, 200, 255)  # yellow-blue for car label
LINE_COLOR = (50, 50, 255)  # red line
TEXT_COLOR = (255, 255, 255)


def main():
    # Verify files
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video file not found: {VIDEO_PATH}")

    # Peek first frame to determine geometry and line position
    cap = cv2.VideoCapture(VIDEO_PATH)
    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        raise RuntimeError("Failed to read first frame from video")

    h, w = first.shape[:2]
    if ORIENTATION == "horizontal":
        line_y = LINE_POS if isinstance(LINE_POS, int) else h // 2
        line_x = None
    else:
        line_x = LINE_POS if isinstance(LINE_POS, int) else w // 2
        line_y = None

    # Prepare writer
    writer = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (w, h))

    cap.release()

    # Load YOLO model (ByteTrack IDs via track())
    model = YOLO(MODEL_PATH)

    # Tracking state
    prev_side = {}
    in_count = 0
    out_count = 0

    if DISPLAY:
        cv2.namedWindow("IN-OUT", cv2.WINDOW_NORMAL)

    # Iterate tracked results from the video
    for result in model.track(
        source=VIDEO_PATH,
        stream=True,
        tracker="bytetrack.yaml",
        persist=True,
        classes=[PERSON_CLASS, CAR_CLASS],
        conf=0.25,
        verbose=False,
    ):
        frame = result.orig_img.copy()

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            # Still draw line and counts
            frame = draw_line(frame, ORIENTATION, line_x, line_y)
            draw_counts(frame, in_count, out_count)
            if DISPLAY:
                cv2.imshow("IN-OUT", frame)
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
            if writer is not None:
                writer.write(frame)
            continue

        for b in boxes:
            xyxy = b.xyxy[0].tolist()
            cls = int(b.cls.item()) if b.cls is not None else -1
            tid = int(b.id.item()) if b.id is not None else None

            if cls not in (PERSON_CLASS, CAR_CLASS):
                continue
            x1, y1, x2, y2 = map(int, xyxy)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Count transitions across the line for cars only
            if tid is not None and cls == CAR_CLASS:
                side_now = point_side(cx, cy, ORIENTATION, line_x, line_y)
                side_prev = prev_side.get(tid)
                if side_prev is not None and side_prev != side_now:
                    if ORIENTATION == "horizontal":
                        if side_prev == "top" and side_now == "bottom":
                            in_count += 1
                        elif side_prev == "bottom" and side_now == "top":
                            out_count += 1
                    else:  # vertical
                        if side_prev == "left" and side_now == "right":
                            in_count += 1
                        elif side_prev == "right" and side_now == "left":
                            out_count += 1
                prev_side[tid] = side_now

            # Draw box + label
            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
            if cls == CAR_CLASS:
                label = f"car#{tid}" if tid is not None else "car"
                cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, CAR_COLOR, 2)
            else:
                cv2.putText(frame, "person", (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PERSON_COLOR, 2)

            # center point for reference
            cv2.circle(frame, (cx, cy), 3, (255, 255, 0), -1)

        frame = draw_line(frame, ORIENTATION, line_x, line_y)
        draw_counts(frame, in_count, out_count)

        if DISPLAY:
            cv2.imshow("IN-OUT", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
        if writer is not None:
            writer.write(frame)

    if writer is not None:
        writer.release()
    if DISPLAY:
        cv2.destroyAllWindows()


def point_side(cx, cy, orientation, line_x, line_y):
    if orientation == "horizontal":
        assert line_y is not None
        return "top" if cy < line_y else "bottom"
    else:
        assert line_x is not None
        return "left" if cx < line_x else "right"


def draw_line(frame, orientation, line_x, line_y):
    h, w = frame.shape[:2]
    if orientation == "horizontal":
        y = line_y
        cv2.line(frame, (0, y), (w, y), LINE_COLOR, 2)
    else:
        x = line_x
        cv2.line(frame, (x, 0), (x, h), LINE_COLOR, 2)
    return frame


def draw_counts(frame, in_cnt, out_cnt):
    cv2.putText(frame, f"IN: {in_cnt}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_COLOR, 2)
    cv2.putText(frame, f"OUT: {out_cnt}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT_COLOR, 2)


if __name__ == "__main__":
    main()