YOLO Person/Car Detection with Simple Car In/Out Counting

Overview
- One-file run: open `Road.mp4`, show live detection, press `q` to quit.
- Detects only `Person` and `Car` using COCO-pretrained YOLO (`yolov8n.pt`).
- Counts cars crossing a horizontal line at half the frame.

Prerequisites
- Python 3.9+
- Install dependencies: `pip install -r requirements.txt`

Run
- `python main.py`
- Make sure `Road.mp4` is in the project folder.

How counting works
- Horizontal line at half height.
- Top (A) → Bottom (B) increments `IN`; Bottom → Top increments `OUT`.
- Only cars are counted; persons are shown but not counted.

Notes
- Uses ByteTrack via Ultralytics for stable car IDs.
- If no window appears, ensure `opencv-python` (not headless) is installed and a desktop GUI is available.