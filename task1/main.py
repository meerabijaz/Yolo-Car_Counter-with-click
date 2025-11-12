import os
import sys
import cv2
from ultralytics import YOLO


CAR_CLASS = 2  # COCO index for 'car'
PERSON_CLASS = 0  # COCO index for 'person'


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    video_path = os.path.join(base_dir, "Road.mp4")
    if not os.path.exists(video_path):
        print(f"Error: '{video_path}' not found. Place Road.mp4 in the project folder.")
        sys.exit(1)

    model = YOLO("yolov8n.pt")

    window_name = "YOLO Click Detect"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Interaction state
    click_pt = None  # last click position (x, y)
    selected_ids = set()  # set of track IDs currently selected
    selected_classes = {}  # tid -> class (CAR_CLASS or PERSON_CLASS)

    def on_mouse(event, x, y, flags, param):
        nonlocal click_pt
        if event == cv2.EVENT_LBUTTONDOWN:
            click_pt = (x, y)
            # selection handled per-frame based on boxes under the click
        elif event == cv2.EVENT_RBUTTONDOWN:
            click_pt = None
            selected_ids.clear()
            selected_classes.clear()

    cv2.setMouseCallback(window_name, on_mouse)

    # Use Ultralytics tracking stream to get stable IDs (ByteTrack)
    stream = model.track(
        source=video_path,
        stream=True,
        tracker="bytetrack.yaml",
        classes=[PERSON_CLASS, CAR_CLASS],
        persist=True,
        verbose=False,
    )

    for result in stream:
        frame = result.orig_img.copy()
        h, w = frame.shape[:2]

        # Instructions overlay
        cv2.putText(frame, "Left-click to detect; Right-click to clear; q to quit",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Draw clicked point for reference
        if click_pt is not None:
            cv2.circle(frame, click_pt, 5, (0, 255, 255), -1)

        boxes = result.boxes
        if boxes is not None:
            # If user clicked, toggle selection for the object under the click
            if click_pt is not None:
                cx_click, cy_click = click_pt
                toggled = False
                for i in range(len(boxes)):
                    xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                    cls = int(boxes.cls[i].item())
                    tid = None
                    if boxes.id is not None:
                        tmp = boxes.id[i].item()
                        if tmp is not None:
                            tid = int(tmp)
                    if tid is None:
                        continue
                    x1, y1, x2, y2 = xyxy
                    # Toggle only if clicked point lies inside the box and class is person/car
                    if x1 <= cx_click <= x2 and y1 <= cy_click <= y2 and (cls in (CAR_CLASS, PERSON_CLASS)):
                        if tid in selected_ids:
                            selected_ids.remove(tid)
                            selected_classes.pop(tid, None)
                        else:
                            selected_ids.add(tid)
                            selected_classes[tid] = cls
                        toggled = True
                        break
                # Reset click after processing to avoid repeated toggles
                if toggled:
                    click_pt = None

            # Draw all selected objects present in current frame
            for i in range(len(boxes)):
                tid = None
                if boxes.id is not None:
                    tmp = boxes.id[i].item()
                    if tmp is not None:
                        tid = int(tmp)
                if tid is None or tid not in selected_ids:
                    continue
                xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                cls = int(boxes.cls[i].item())
                if cls not in (CAR_CLASS, PERSON_CLASS):
                    continue
                x1, y1, x2, y2 = xyxy
                color = (0, 255, 0) if cls == CAR_CLASS else (255, 0, 0)
                label = "car" if cls == CAR_CLASS else "person"
                if cls == CAR_CLASS:
                    label += f" #{tid}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow(window_name, frame)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()