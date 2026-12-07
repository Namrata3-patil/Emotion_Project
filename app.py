import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# 1. Load the trained brain
model = load_model('emotion_model.h5')
emotion_dict = {0: "Angry", 1: "Disgust", 2: "Fear", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprise"}

# 2. UI Setup
st.title("😊 Facial Emotion Recognition")
st.write("Using your trained AI model to detect emotions in real-time.")

# 3. Camera Input
img_file_buffer = st.camera_input("Take a picture of yourself")

if img_file_buffer is not None:
    # Convert image to OpenCV format
    bytes_data = img_file_buffer.getvalue()
    cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
    
    # Preprocess for the AI (Grayscale and 48x48)
    gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
    
    # Use OpenCV to find the face (simple version)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
        
        # Predict!
        prediction = model.predict(cropped_img)
        maxindex = int(np.argmax(prediction))
        final_emotion = emotion_dict[maxindex]
        
        # 1. Clearer Header
        st.header(f"Detected Emotion: {final_emotion}")
        
        # 2. Fixed Balloon Logic
        if final_emotion == "Happy":
            st.balloons()
        
        # 3. Add a specific check for Sad to troubleshoot
        if final_emotion == "Sad":
            st.info("The AI detected sadness. Hope you're doing okay!")