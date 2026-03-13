import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# Page config
st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌾", layout="centered")

# Title
st.title("🌾 Plant Disease Classifier")
st.markdown("Upload a leaf image to identify diseases")

# Load model and labels
@st.cache_resource
def load_model_and_labels():
    model = load_model("plant_disease_classifier.h5")
    with open("class_labels.txt") as f:
        labels = [line.strip().split(". ")[1] for line in f if ". " in line]
    return model, labels

try:
    model, labels = load_model_and_labels()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Upload image
uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded_file:
    # Display image
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Image")
        st.image(image, use_column_width=True)
    
    # Preprocess and predict
    img = image.convert("RGB").resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    with st.spinner("Analyzing..."):
        predictions = model.predict(img_array, verbose=0)
        pred_class = np.argmax(predictions[0])
        confidence = predictions[0][pred_class]
        pred_label = labels[pred_class].replace("_", " ")
    
    # Display results
    with col2:
        st.subheader("Prediction")
        
        is_healthy = "healthy" in labels[pred_class].lower()
        
        if is_healthy:
            st.success(f"✅ {pred_label}")
            st.metric("Status", "Healthy")
        else:
            st.error(f"⚠️ {pred_label}")
            st.metric("Status", "Disease Detected")
        
        st.metric("Confidence", f"{confidence*100:.1f}%")
        
        # All predictions (optional expandable)
        with st.expander("View All Predictions"):
            pred_data = [(labels[i].replace("_", " "), predictions[0][i]) for i in range(len(labels))]
            pred_data.sort(key=lambda x: x[1], reverse=True)
            for label, prob in pred_data:
                st.write(f"{label}: {prob*100:.1f}%")
else:
    st.info("📤 Upload a leaf image to start")

st.markdown("---")
st.markdown("**14 Classes**: Pepper, Potato, Tomato diseases + Healthy | **Accuracy**: 95-97%")
