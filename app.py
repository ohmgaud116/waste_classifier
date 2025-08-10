# --- Importing Required Libraries ---
import streamlit as st  # For building interactive web apps
import pandas as pd  # For handling tabular data
import numpy as np  # For numerical computations
import os  # To interact with the file system
import cv2  # OpenCV for image processing
from PIL import Image  # For handling image files
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase, WebRtcMode  # For webcam streaming
import tensorflow as tf  # TensorFlow for loading and using deep learning models
from tensorflow.keras.models import load_model  # Function to load Keras models

# --- CONFIGURATION ---
MODEL_PATH = 'models/waste_classifier_model.h5'  # Path to the saved trained model
IMG_HEIGHT, IMG_WIDTH = 128, 128  # Standard image dimensions required by the model
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'organic']  # Waste categories

# --- Load Model with Caching ---
@st.cache_resource(show_spinner="Loading model...")
def load_model_cached():
    # Check if model file exists
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at: {MODEL_PATH}")
        st.stop()  # Stop execution if model is missing
    return load_model(MODEL_PATH)  # Load the model from the path

# Load the model once and reuse
model = load_model_cached()

# --- Video Frame Processor Class for Live Camera ---
class WasteVideoProcessor(VideoTransformerBase):
    def __init__(self):
        self.model = model  # Load the trained model
        self.class_names = CLASS_NAMES  # Class labels

    def transform(self, frame):
        # Convert incoming video frame to NumPy array
        img = frame.to_ndarray(format="bgr24")

        # Convert BGR to RGB (OpenCV uses BGR format)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Resize image to model input size
        img_resized = cv2.resize(img_rgb, (IMG_WIDTH, IMG_HEIGHT))

        # Normalize pixel values (0-255) to (0-1)
        img_normalized = img_resized / 255.0

        # Add batch dimension (1, height, width, channels)
        img_input = np.expand_dims(img_normalized, axis=0)

        # Get prediction from the model
        prediction = self.model.predict(img_input, verbose=0)

        # Find the predicted class index and confidence
        pred_index = np.argmax(prediction[0])
        confidence = prediction[0][pred_index] * 100

        # Create label string with class and confidence
        label = f"{self.class_names[pred_index]} ({confidence:.2f}%)"

        # Draw a rectangle and prediction label on the video frame
        cv2.rectangle(img, (10, 10), (300, 50), (0, 0, 0), -1)
        cv2.putText(img, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Return the processed frame
        return img

# --- Streamlit Web UI ---
st.set_page_config(page_title="Waste Classifier", layout="wide")  # Set page title and layout
st.sidebar.title("Navigation")  # Sidebar title
page = st.sidebar.radio("Go to", ["Live Camera", "Upload Image", "About"])  # Page selection

# --- Live Camera Page ---
if page == "Live Camera":
    st.title("♻️ Live Waste Classifier")
    st.info("Allow browser camera access when prompted.")

    # Start webcam and stream frames using WebRTC
    webrtc_streamer(
        key="live",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        video_processor_factory=WasteVideoProcessor,  # Use custom frame processor
        media_stream_constraints={"video": True, "audio": False},  # Only use video
        async_transform=True  # Async processing for better performance
    )

# --- Upload Image Page ---
elif page == "Upload Image":
    st.title("📷 Upload an Image")

    # File uploader widget for images
    uploaded_file = st.file_uploader("Upload a waste image...", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        # Open and display uploaded image
        img = Image.open(uploaded_file).convert("RGB")
        st.image(img, caption="Uploaded Image", use_column_width=True)

        # Preprocess image for prediction
        img_resized = img.resize((IMG_WIDTH, IMG_HEIGHT))
        img_array = np.array(img_resized) / 255.0  # Normalize
        img_input = np.expand_dims(img_array, axis=0)  # Add batch dimension

        # Predict waste type using the model
        prediction = model.predict(img_input, verbose=0)
        pred_index = np.argmax(prediction[0])
        confidence = prediction[0][pred_index] * 100

        # Show prediction result
        st.success(f"Prediction: **{CLASS_NAMES[pred_index]}** ({confidence:.2f}%)")

        # Show confidence scores for all classes
        st.subheader("Confidence Scores")
        df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Confidence (%)": prediction[0] * 100
        }).sort_values(by="Confidence (%)", ascending=False)

        # Display confidence as a styled table
        st.dataframe(df.style.format({"Confidence (%)": "{:.2f}"}))

# --- About Page ---
elif page == "About":
    st.title("📄 About the Project")
    st.markdown("""
    This is an AI-powered waste classification app built using:

    - **TensorFlow**: For training a CNN (MobileNetV2)
    - **Streamlit**: For the interactive frontend
    - **OpenCV**: For image handling
    - **Streamlit WebRTC**: For live webcam integration

    **Use Cases**:
    - Education and awareness
    - Prototype for automated waste sorting systems
    - Promoting responsible waste disposal
    """)
