import cv2
import time
import torch
from collections import defaultdict
from ultralytics import YOLO

# --- Settings ---
MODEL_WEIGHTS = "yolov8s.pt"     # swap to yolov8s.pt for better accuracy
CONF_THRESH   = 0.25
TRACKER_YAML  = "bytetrack.yaml" # Ultralytics built-in tracker
CAMERA_SRC    = 0                # change to RTSP/HTTP URL for IP cams

# --- Init ---
device = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO(MODEL_WEIGHTS)
model.to(device)

# Unique counters per class (counts distinct track IDs ever seen)
seen_ids_per_class = defaultdict(set)

# Video writer toggled with 'v'
writer = None
recording = False
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# For FPS
prev_time = time.time()
fps = 0.0

window_name = "YOLOv8 Tracking + Counting  (q: quit, v: record, s: screenshot)"

# Warm-up a cap to get frame size for writer when needed
cap_probe = cv2.VideoCapture(CAMERA_SRC)
if not cap_probe.isOpened():
    raise RuntimeError("Cannot open camera/source.")
ret, probe_frame = cap_probe.read()
cap_probe.release()
if not ret:
    raise RuntimeError("Cannot read initial frame from source.")
h0, w0 = probe_frame.shape[:2]

# Stream results with built-in tracker (persist IDs)
result_stream = model.track(
    source=CAMERA_SRC,
    stream=True,
    tracker=TRACKER_YAML,
    conf=CONF_THRESH,
    iou=0.45,
    persist=True,
    verbose=False,
    show=False  # we draw manually
)

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

screenshot_idx = 0

def draw_panel(img, fps_val):
    """Draw info panel with counts and FPS."""
    panel_h = 28 + 18 * min(12, len(seen_ids_per_class))  # cap panel height
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (300, max(60, panel_h)), (0, 0, 0), -1)
    alpha = 0.55
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    y = 20
    cv2.putText(img, f"Device: {device.upper()} | FPS: {fps_val:.1f}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    y += 22
    cv2.putText(img, "Unique objects seen:", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    y += 20

    # Sort by total count desc for readability
    items = sorted(
        ((cls_name, len(ids)) for cls_name, ids in seen_ids_per_class.items() if ids),
        key=lambda x: -x[1]
    )[:12]

    for cls_name, count in items:
        cv2.putText(img, f"- {cls_name}: {count}",
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        y += 18

    return img

try:
    for r in result_stream:
        # r.plot() draws bboxes, labels, and TRACK IDs
        frame = r.plot()

        # Update unique counters using IDs from tracker
        boxes = r.boxes
        if boxes is not None and boxes.id is not None and len(boxes) > 0:
            ids  = boxes.id.int().tolist()
            clss = boxes.cls.int().tolist()
            for track_id, cls_idx in zip(ids, clss):
                cls_name = model.names[int(cls_idx)]
                seen_ids_per_class[cls_name].add(int(track_id))

        # FPS calc (simple moving)
        now = time.time()
        dt = now - prev_time
        prev_time = now
        if dt > 0:
            fps = (fps * 0.8) + (0.2 * (1.0 / dt))

        # Draw info panel
        draw_panel(frame, fps)

        # If recording, init writer if needed and write frame
        if recording and writer is None:
            out_path = time.strftime("detections_%Y%m%d_%H%M%S.mp4")
            writer = cv2.VideoWriter(out_path, fourcc, 30, (frame.shape[1], frame.shape[0]))
            print(f"[REC] Writing to {out_path}")

        if writer is not None:
            writer.write(frame)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('v'):
            recording = not recording
            if not recording and writer is not None:
                writer.release()
                writer = None
                print("[REC] Stopped.")
        elif key == ord('s'):
            path = f"snap_{screenshot_idx:03d}.jpg"
            cv2.imwrite(path, frame)
            screenshot_idx += 1
            print(f"[SNAP] Saved {path}")

finally:
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()