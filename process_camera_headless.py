import cv2
import time
from ultralytics import YOLO

# load the model
detector = YOLO("./model/traffic_sign_detector.pt", task="detect")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to open the camera")
    exit()

print("Camera is running continuously in the background and detecting signs...")
print("Press Ctrl+C to stop in the terminal.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Re-trying...")
        time.sleep(1)
        continue
    
    # Run detection (verbose=False to keep the console clean-ish)
    detections = detector(frame, verbose=False)
    
    for detection in detections:
        # Check if any bounding boxes exist
        if len(detection.boxes) > 0:
            for bbox in detection.boxes:
                class_id = int(bbox.cls)
                class_name = detection.names[class_id]
                confidence = float(bbox.conf)
                
                print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Detected: {class_name} ({confidence:.2f} confidence)")
                
                # Optional: draw the box and save the image when a sign is detected
                x1, y1, x2, y2 = [int(i) for i in bbox.xyxy[0]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{class_name} {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imwrite(f"runs/detect/latest_detection.jpg", frame)

    # Note: no cv2.imshow() here, so no window will pop up and it won't ever pause on UI rendering.
