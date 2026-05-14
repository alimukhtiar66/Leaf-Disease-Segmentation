from feature_extraction import extract_patch_features
import cv2
import numpy as np
import streamlit as st
import joblib

# ==============================
# Page Configuration
# ==============================
st.set_page_config(
    page_title="Leaf Disease Detection",
    page_icon="🍃",
    layout="centered"
)

# ==============================
# Custom CSS for better look
# ==============================
st.markdown("""
<style>
.main {
    background-color: #f6f9f6;
}
.title-text {
    font-size: 36px;
    font-weight: bold;
    color: #2e7d32;
    text-align: center;
}
.subtitle-text {
    font-size: 16px;
    color: #555;
    text-align: center;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ==============================
# Parameters
# ==============================
PATCH_SIZE = 2
GLCM_LEVELS = 16
IMAGE_SIZE  = 128

# ==============================
# Load Model
# ==============================
@st.cache_resource
def load_model():
    return joblib.load("leaf_disease_model.pkl", mmap_mode="r")

model = load_model()



# ==============================
# Header
# ==============================
st.markdown('<div class="title-text">🍃 Leaf Disease Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle-text">Upload a leaf image to visually identify diseased regions</div><br>', unsafe_allow_html=True)

# ==============================
# Upload Section
# ==============================
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("📤 Upload Leaf Image", type=["jpg", "jpeg", "png"])
    st.markdown('</div>', unsafe_allow_html=True)

# ==============================
# Prediction
# ==============================
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    output_img = img.copy()

    diseased_patches = 0
    total_patches = 0

    for i in range(0, IMAGE_SIZE, PATCH_SIZE):
        for j in range(0, IMAGE_SIZE, PATCH_SIZE):
            patch = img[i:i+PATCH_SIZE, j:j+PATCH_SIZE]
            feats, _ = extract_patch_features(patch)   # YOUR FUNCTION
            label = model.predict([feats])[0]

            if label == 1:
                overlay = output_img.copy()
                cv2.rectangle(
                    overlay,
                    (j, i),
                    (j+PATCH_SIZE, i+PATCH_SIZE),
                    (0, 0, 255),
                    -1
                )
                cv2.addWeighted(overlay, 0.4, output_img, 0.6, 0, output_img)
                diseased_patches += 1

            total_patches += 1

    # ==============================
    # Severity Calculation
    # ==============================
    severity = (diseased_patches / total_patches) * 100

    if severity < 5:
        status = "Healthy Leaf 🌿"
        color = "green"
    elif severity < 20:
        status = "Mild Disease ⚠️"
        color = "orange"
    else:
        status = "Severe Disease ❌"
        color = "red"

    # ==============================
    # Display Result
    # ==============================
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("🔍 Detection Result")
    st.image(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB), use_column_width=True)

    st.markdown(f"### 🩺 Status: :{color}[{status}]")
    st.progress(min(int(severity), 100))
    st.write(f"**Disease Severity:** {severity:.2f}%")

    st.markdown('</div>', unsafe_allow_html=True)

# ==============================
# Footer
# ==============================
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown(
    "<center>Developed for Final Year Project | Machine Learning & Image Processing</center>",
    unsafe_allow_html=True
)
