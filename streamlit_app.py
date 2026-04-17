import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import cv2
from ultralytics import YOLO
import av

st.set_page_config(page_title="Traffic Sign Detector", layout="centered")
st.title("🚦 YOLOv11 Real-Time Traffic Sign Detector (Cloud Version)")
st.markdown("Click **Start** underneath the video feed to grant camera permissions and stream your camera securely to the cloud for inference.")

# Load model using st.cache_resource so it doesn't reload on every UI interaction
@st.cache_resource
def load_model():
    return YOLO("./model/traffic_sign_detector.pt", task="detect")

detector = load_model()

# STUN servers help WebRTC traverse firewalls to establish peer-to-peer connections over the internet
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
    # Convert WebRTC av frame format to a numpy array (OpenCV format)
    img = frame.to_ndarray(format="bgr24")
    
    # Detect objects
    detections = detector(img, verbose=False)
    for detection in detections:
        for bbox in detection.boxes:
            x1, y1, x2, y2 = [int(i) for i in bbox.xyxy[0]]
            class_id = int(bbox.cls)
            class_name = detection.names[class_id]
            confidence = float(bbox.conf)
            
            # Draw boxes and labels directly onto the image array
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{class_name} {confidence:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Return the annotated frame back to the browser
    return av.VideoFrame.from_ndarray(img, format="bgr24")

# webrtc_streamer handles all the complex streaming architecture internally
webrtc_streamer(
    key="traffic-sign-detector",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=RTC_CONFIGURATION,
    video_frame_callback=video_frame_callback,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)
