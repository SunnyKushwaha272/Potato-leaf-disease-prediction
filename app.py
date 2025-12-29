import streamlit as st
import numpy as np
from PIL import Image
from keras.layers import TFSMLayer
from keras.models import Sequential

# Page Configuration
st.set_page_config(
    page_title="Potato Disease Prediction",
    layout="centered",
    initial_sidebar_state="expanded"
)


# Load Model (Keras 3 Safe)
MODEL_PATH = "saved_models/1"

model = Sequential([
    TFSMLayer(MODEL_PATH, call_endpoint="serving_default")
])

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]


# Sidebar with Expanders
with st.sidebar:
    st.title("📂 Project Information")

    with st.expander("📌 Project Overview", expanded=True):
        st.write("""
        This project uses a **Convolutional Neural Network (CNN)** to classify
        potato leaf images into:
        - Early Blight
        - Late Blight
        - Healthy

        The goal is to assist in early disease detection using deep learning.
        """)

    with st.expander("📊 Dataset Details"):
        st.write("""
        - Dataset: **PlantVillage**
        - Image Size: **256 × 256**
        - Total Classes: **3**
        - Images are captured under controlled conditions
        """)

    with st.expander("🧠 Model Architecture"):
        st.write("""
        - CNN with multiple Conv2D and MaxPooling layers  
        - Data augmentation (flip & rotation)  
        - Dense layers with **Softmax** output  
        - Loss: Sparse Categorical Crossentropy
        """)

    with st.expander("⚙️ Prediction Workflow"):
        st.write("""
        1. Upload a potato leaf image  
        2. Image is resized automatically  
        3. CNN extracts visual features  
        4. Softmax outputs class probabilities  
        """)

    with st.expander("⚠️ Disclaimer"):
        st.write("""
        This application is intended for **educational and research purposes only**.
        It should not replace professional agricultural diagnosis.
        """)


# Main Interface

st.title("🥔 Potato Disease Prediction")
st.write("Upload a potato leaf image to identify the disease.")

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    image = image.resize((256, 256))
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)

    prediction_dict = model.predict(img_array)
    prediction = list(prediction_dict.values())[0]

    predicted_class = CLASS_NAMES[np.argmax(prediction)]
    confidence = float(np.max(prediction)) * 100

    st.success(f"Prediction: {predicted_class}")
    st.info(f"Confidence: {confidence:.2f}%")

    st.subheader("📈 Class Probabilities")
    prob_data = {
        CLASS_NAMES[i]: float(prediction[0][i])
        for i in range(len(CLASS_NAMES))
    }
    st.bar_chart(prob_data)

