# import libraries
from ultralytics import YOLO
import cv2

# initialize the detector model
detector = YOLO("./model/traffic_sign_detector.pt", task="detect")

# initialize camera feed (1 is usually the integrated webcam if 0 is an external/virtual one)
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

# check for errors
if not cap.isOpened():
    print("Unable to open the camera")
    exit()

# processing
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    # Run the model on the camera frame
    detections = detector(frame, verbose=False)
    
    for detection in detections:
        for bbox in detection.boxes:
            x1, y1, x2, y2 = bbox.xyxy[0]  # Get bounding box coordinates
            
            # Convert to integers
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Get class name using the class ID
            class_id = int(bbox.cls)
            class_name = detection.names[class_id]
            
            # Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Display the class name on the image
            cv2.putText(frame, class_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Real-Time Traffic Sign Detector", frame)

    # Break early on 'q' key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
