import os
import sys

from torch.ao.nn.quantized.functional import threshold
from ultralytics import YOLO
import cv2

# Load model YOLO
model = YOLO("yolo11s.pt")
info = model.info()
print(info)
with open("model_info.txt", "w", encoding="utf-8") as f:
    f.write(str(info))

# Load cam
s = 0
if len(sys.argv) > 1:
    s = sys.argv[1]
cap = cv2.VideoCapture(s)

# Set threshold
# threshold = 0.5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if s == 0:
        frame = cv2.flip(frame, 1)
    results = model(frame, stream=True)  # Xử lý các frame 1 cách liên tục

    count_person = 0

    for r in results:
        boxes = r.boxes
        for box in boxes:
            conf = float(box.conf[0])

            # if conf < threshold:
            #     continue

            x1, y1, x2, y2 = box.xyxy[0]
            cls = int(box.cls[0])
            label = model.names[cls]

            if cls == 0:
                count_person += 1
            else:
                continue

            # Vẽ bounding box
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
            # cv2.putText(frame, f"{label} {conf:.2f}", (int(x1), int(y1) - 10),
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)

    cv2.putText(frame, f"Person: {count_person}", (20, 40),  # (x, y)
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("YOLOv8", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
