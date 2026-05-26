import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
import json
import pandas as pd

from PIL import Image
import plotly.graph_objects as go

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="Road Damage Detection",
    page_icon="🚧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ================= CUSTOM CSS =================

st.markdown("""
<style>

/* ================= GOOGLE FONT ================= */

@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;600;700;800&family=Poppins:wght@300;400;500;600;700&display=swap');

/* ================= GLOBAL ================= */

html, body, [class*="css"]  {
    font-family: 'Poppins', sans-serif;
}

/* ================= MAIN BACKGROUND ================= */

.stApp {

    background:
        radial-gradient(circle at top left, rgba(56,189,248,0.18), transparent 25%),
        radial-gradient(circle at bottom right, rgba(168,85,247,0.18), transparent 25%),
        linear-gradient(135deg, #020617, #0f172a, #111827);

    color: white;

    overflow-x: hidden;
}

/* ================= HIDE STREAMLIT ================= */

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

/* ================= HERO ================= */

.hero {

    position: relative;

    overflow: hidden;

    padding: 55px 35px;

    border-radius: 32px;

    text-align: center;

    background: rgba(255,255,255,0.06);

    border: 1px solid rgba(255,255,255,0.08);

    backdrop-filter: blur(22px);

    box-shadow:
        0 10px 45px rgba(0,0,0,0.45),
        inset 0 0 35px rgba(255,255,255,0.02);

    margin-bottom: 35px;
}

/* Animated Glow */

.hero::before {

    content: "";

    position: absolute;

    width: 500px;
    height: 500px;

    background: radial-gradient(circle,
        rgba(56,189,248,0.18),
        transparent 70%);

    top: -180px;
    left: -180px;

    animation: floatGlow 7s infinite alternate;
}

.hero::after {

    content: "";

    position: absolute;

    width: 450px;
    height: 450px;

    background: radial-gradient(circle,
        rgba(168,85,247,0.15),
        transparent 70%);

    bottom: -180px;
    right: -180px;

    animation: floatGlow2 8s infinite alternate;
}

@keyframes floatGlow {

    from {transform: translate(0px,0px);}
    to {transform: translate(40px,40px);}
}

@keyframes floatGlow2 {

    from {transform: translate(0px,0px);}
    to {transform: translate(-40px,-40px);}
}

/* ================= MAIN TITLE ================= */

.main-title {

    position: relative;

    z-index: 1;

    font-family: 'Orbitron', sans-serif;

    font-size: 72px;

    font-weight: 800;

    letter-spacing: 2px;

    background: linear-gradient(
        to right,
        #38bdf8,
        #818cf8,
        #22d3ee,
        #38bdf8
    );

    background-size: 300% auto;

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;

    animation: shimmer 6s linear infinite;

    margin-bottom: 15px;
}

@keyframes shimmer {

    0% {background-position: 0% center;}
    100% {background-position: 300% center;}
}

/* ================= SUBTITLE ================= */

.sub-title {

    position: relative;

    z-index: 1;

    font-size: 22px;

    color: #cbd5e1;

    font-weight: 400;

    line-height: 1.8;
}

/* ================= GLASS CARD ================= */

.glass-card {

    background: rgba(255,255,255,0.06);

    border: 1px solid rgba(255,255,255,0.08);

    backdrop-filter: blur(16px);

    border-radius: 28px;

    padding: 35px;

    margin-bottom: 28px;

    box-shadow:
        0 10px 35px rgba(0,0,0,0.35),
        inset 0 0 20px rgba(255,255,255,0.02);

    transition: 0.4s ease;
}

.glass-card:hover {

    transform: translateY(-5px);

    box-shadow:
        0 14px 45px rgba(56,189,248,0.18),
        inset 0 0 20px rgba(255,255,255,0.03);
}

/* ================= TITLES ================= */

.section-title {

    font-size: 34px;

    font-weight: 700;

    margin-bottom: 22px;

    color: #38bdf8;

    text-shadow: 0 0 15px rgba(56,189,248,0.4);
}

/* ================= TEXT ================= */

.normal-text {

    color: #e2e8f0;

    line-height: 2.1;

    font-size: 18px;
}

/* ================= FILE UPLOADER ================= */

[data-testid="stFileUploader"] {

    border-radius: 24px;

    padding: 30px;

    border: 2px dashed rgba(56,189,248,0.6);

    background: rgba(255,255,255,0.03);

    transition: 0.3s ease;
}

[data-testid="stFileUploader"]:hover {

    background: rgba(56,189,248,0.08);

    transform: scale(1.01);
}

/* ================= IMAGE ================= */

img {

    border-radius: 24px;

    box-shadow: 0 8px 35px rgba(0,0,0,0.45);
}

/* ================= PREDICTION CARD ================= */

.prediction-card {

    border-radius: 30px;

    padding: 40px;

    text-align: center;

    background:
        linear-gradient(
            135deg,
            rgba(14,165,233,0.18),
            rgba(99,102,241,0.18)
        );

    border: 1px solid rgba(255,255,255,0.08);

    backdrop-filter: blur(18px);

    box-shadow:
        0 12px 40px rgba(0,0,0,0.4),
        0 0 35px rgba(56,189,248,0.12);

    animation: pulseGlow 3s infinite;
}

@keyframes pulseGlow {

    0% {transform: scale(1);}
    50% {transform: scale(1.015);}
    100% {transform: scale(1);}
}

/* ================= RECOMMEND CARD ================= */

.recommend-card {

    border-radius: 28px;

    padding: 35px;

    background:
        linear-gradient(
            135deg,
            rgba(239,68,68,0.15),
            rgba(127,29,29,0.22)
        );

    border: 1px solid rgba(239,68,68,0.22);

    box-shadow:
        0 10px 40px rgba(0,0,0,0.35);

    margin-top: 28px;
}

/* ================= METRICS ================= */

.metric {

    font-size: 21px;

    color: #cbd5e1;

    margin-top: 14px;
}

.metric-big {

    font-size: 48px;

    font-weight: 800;

    color: white;

    text-shadow: 0 0 15px rgba(255,255,255,0.2);
}

/* ================= BUTTON ================= */

.stButton > button {

    background:
        linear-gradient(
            to right,
            #0ea5e9,
            #2563eb,
            #7c3aed
        );

    color: white;

    border: none;

    border-radius: 18px;

    padding: 14px 34px;

    font-size: 17px;

    font-weight: 600;

    transition: 0.3s ease;

    box-shadow: 0 8px 25px rgba(37,99,235,0.3);
}

.stButton > button:hover {

    transform: translateY(-3px) scale(1.02);

    box-shadow: 0 12px 30px rgba(56,189,248,0.35);
}

/* ================= SCROLLBAR ================= */

::-webkit-scrollbar {
    width: 10px;
}

::-webkit-scrollbar-thumb {

    background:
        linear-gradient(
            #38bdf8,
            #818cf8
        );

    border-radius: 10px;
}

/* ================= RESPONSIVE ================= */

@media screen and (max-width: 768px) {

    .main-title {
        font-size: 42px;
    }

    .section-title {
        font-size: 26px;
    }

    .sub-title {
        font-size: 18px;
    }
}

</style>
""", unsafe_allow_html=True)

# ================= HERO SECTION =================

st.markdown("""
<div class="hero">

    <div class="main-title">
        🚧 AI-Based Road Damage Detection System
    </div>

    <div class="sub-title">
        Smart City Infrastructure Monitoring using CNN
    </div>

</div>
""", unsafe_allow_html=True)

# ================= ABOUT SECTION =================

st.markdown('<div class="glass-card">', unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">📌 About the Project</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="normal-text">

Road infrastructure monitoring is critical for public safety and smart city development.<br><br>

Manual road inspection is time-consuming, costly, and inefficient.<br><br>

This system uses Convolutional Neural Networks (CNNs) to automatically detect road damage types from uploaded images.<br><br>

Industry Applications:<br>
✅ Smart Cities<br>
✅ Autonomous Vehicles<br>
✅ Municipal Road Monitoring<br>
✅ Highway Safety Systems<br>
✅ AI Infrastructure Analytics

</div>
""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ================= LOAD MODEL =================

model = tf.keras.models.load_model(
    "road_damage_cnn.keras"
)

# ================= LOAD LABELS =================

with open("label_mapping.json", "r") as f:
    label_map = json.load(f)

idx_to_label = {
    v:k for k,v in label_map.items()
}

# ================= IMAGE PREPROCESS =================

IMG_SIZE = 224

def preprocess_image(image):

    image = np.array(image)

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = image / 255.0

    image = np.expand_dims(
        image,
        axis=0
    )

    return image

# ================= SEVERITY =================

def get_severity(confidence):

    if confidence > 0.90:
        return "High"

    elif confidence > 0.70:
        return "Medium"

    else:
        return "Low"

# ================= LAYOUT =================

left, right = st.columns([1,1])

# ================= UPLOAD =================

with left:

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📤 Upload Road Image</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    st.markdown('</div>', unsafe_allow_html=True)

# ================= IMAGE PREVIEW =================

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    with right:

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title">🖼 Uploaded Image Preview</div>',
            unsafe_allow_html=True
        )

        st.image(
            image,
            use_container_width=True
        )

        st.markdown('</div>', unsafe_allow_html=True)

    # ================= PREDICTION =================

    processed_image = preprocess_image(image)

    prediction = model.predict(processed_image)

    predicted_index = np.argmax(prediction)

    confidence = float(np.max(prediction))

    predicted_label = idx_to_label[predicted_index]

    severity = get_severity(confidence)

    # ================= PREDICTION CARD =================

    st.markdown(f"""
    <div class="prediction-card">

        <div class="metric-big">
            🚨 {predicted_label.upper()} DETECTED
        </div>

        <div class="metric">
            Confidence Score
        </div>

        <h1 style="font-size:55px;">
            {confidence*100:.2f}%
        </h1>

        <div class="metric">
            Severity Level
        </div>

        <h2 style="font-size:34px;">
            {severity}
        </h2>

    </div>
    """, unsafe_allow_html=True)

    # ================= CHART =================

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📊 Confidence Visualization</div>',
        unsafe_allow_html=True
    )

    probs = prediction[0]

    labels = list(idx_to_label.values())

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=probs,
                text=[f"{p*100:.2f}%" for p in probs],
                textposition='auto'
            )
        ]
    )

    fig.update_layout(
        height=450,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        xaxis_title="Damage Type",
        yaxis_title="Confidence",
        yaxis=dict(range=[0,1])
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown('</div>', unsafe_allow_html=True)

    # ================= RECOMMENDATION =================

    st.markdown('<div class="recommend-card">', unsafe_allow_html=True)

    st.markdown("""
    <h1 style="color:white;">
    ⚠ Maintenance Recommendations
    </h1>
    """, unsafe_allow_html=True)

    if severity == "High":

        st.markdown("""
        <div class="normal-text">

        🔴 Immediate maintenance recommended.<br><br>

        🔴 High-risk road condition detected.<br><br>

        🔴 Repair priority should be urgent.<br><br>

        🔴 Accident risk is significantly increased.

        </div>
        """, unsafe_allow_html=True)

    elif severity == "Medium":

        st.markdown("""
        <div class="normal-text">

        🟠 Moderate road damage detected.<br><br>

        🟠 Maintenance should be scheduled soon.<br><br>

        🟠 Continuous monitoring recommended.<br><br>

        🟠 Preventive repairs can reduce future damage.

        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="normal-text">

        🟢 Minor road damage detected.<br><br>

        🟢 Continue periodic inspections.<br><br>

        🟢 Low immediate safety risk.<br><br>

        🟢 Preventive maintenance recommended.

        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

else:

    st.markdown("""
    <div class="glass-card" style="text-align:center;">

        <h1 style="font-size:40px;">
        🚀 Upload a road image to start AI analysis
        </h1>

        <p style="font-size:20px; color:#cbd5e1;">
        The system will automatically detect potholes, cracks, and manholes.
        </p>

    </div>
    """, unsafe_allow_html=True)