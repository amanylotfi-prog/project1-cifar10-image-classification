# Streamlit demo for Ironhack Project 1 — CIFAR-10, VGG16 fine-tuned
# Run:  streamlit run app.py
# Model file: vgg16_cifar10_finetuned.keras (116 MB, too large for GitHub).
# If it is not next to app.py, the app downloads it from Google Drive
# (file id 1GDyyRUS8_F15iSNSa8WwyxH8IGhOdeLJ) on first run.
import os
import numpy as np
import streamlit as st
from PIL import Image

MODEL_FILE = "vgg16_cifar10_finetuned.keras"
DRIVE_FILE_ID = "1GDyyRUS8_F15iSNSa8WwyxH8IGhOdeLJ"
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

st.set_page_config(page_title="CIFAR-10 — VGG16 demo", layout="centered")
st.title("CIFAR-10 image classifier — VGG16 fine-tuned")
st.write("Ironhack Project 1: Deep Learning — Image Classification with CNN")
st.write("Final test accuracy: **87.56%** (test loss 0.4397) — "
         "from-scratch CNN: 83.69%. Upload a group of photos at once and the model predicts "
         "one of the 10 CIFAR-10 classes for each one.")

if not os.path.exists(MODEL_FILE):
    st.info("Downloading the model file (116 MB) from Google Drive — first run only, please wait...")
    try:
        import gdown
        gdown.download(id=DRIVE_FILE_ID, output=MODEL_FILE, quiet=False)
    except Exception as e:
        st.error("Model file not found: vgg16_cifar10_finetuned.keras")
        st.write("Download it from the Google Drive link in the README, put it in this same folder, next to `app.py`, then run `streamlit run app.py` again.")
        st.stop()
    if not os.path.exists(MODEL_FILE):
        st.error("Model download did not finish. Check the Google Drive link in the README and try again.")
        st.stop()

# Import TensorFlow only after the file check, so the missing-file message is clear.
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_FILE, custom_objects={'preprocess_input': preprocess_input})

model = load_model()
st.success("Model loaded: VGG16 fine-tuned (block5), 87.56% test accuracy.")

uploaded_files = st.file_uploader("Upload one or more images (jpg / png)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

for uploaded in uploaded_files or []:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption=f"Uploaded: {uploaded.name}", use_column_width=True)

    # The model itself does flip/rotation (training only), resizing to 64x64,
    # and preprocess_input inside it, so here we only give it a raw 32x32 image.
    small = image.resize((32, 32))
    x = np.array(small).astype("float32")
    x = np.expand_dims(x, axis=0)

    probs = model.predict(x, verbose=0)[0]
    top3 = np.argsort(probs)[::-1][:3]

    st.subheader(f"Prediction for {uploaded.name}: {CLASS_NAMES[int(top3[0])]} — {probs[top3[0]]:.1%}")
    st.write("Top 3:")
    for i in top3:
        st.write(f"- {CLASS_NAMES[int(i)]}: {probs[i]:.1%}")
    st.write("All 10 class probabilities:")
    st.bar_chart({CLASS_NAMES[i]: float(probs[i]) for i in range(10)})

    st.caption("Note: the model was trained on tiny 32x32 CIFAR-10 photos. "
               "A large, detailed photo will be shrunk to 32x32 first, so it "
               "works best on clear, centred photos of one of the 10 classes. "
               "Cat and dog are the hardest pair — cat F1 0.75, dog F1 0.80 in the final run.")
