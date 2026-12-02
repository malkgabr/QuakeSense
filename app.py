import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tensorflow as tf

from pathlib import Path

# ==========================================
# CONFIG
# ==========================================

st.set_page_config(
    page_title="QuakeSense | AI Seismic Intelligence",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "SeisTask_CNN_Final.keras"

# ==========================================
# LANGUAGE
# ==========================================

if "language" not in st.session_state:
    st.session_state.language = "EN"

lang = st.session_state.language
ar = lang == "AR"

T = {
    "EN": {
        "brand": "QUAKESENSE",
        "tagline": "SEISMIC INTELLIGENCE PLATFORM",
        "overview": "Overview",
        "analysis": "Signal Analysis",
        "performance": "Model Performance",
        "about": "About Project",
        "welcome": "Understand the signals beneath the surface.",
        "subtitle": "AI-powered seismic waveform classification",
        "dataset": "DATASET SAMPLES",
        "architecture": "MODEL ARCHITECTURE",
        "classes": "CLASSIFICATION CLASSES",
        "accuracy": "TEST ACCURACY",
        "system": "SYSTEM OVERVIEW",
        "system_desc": "An intelligent deep learning platform designed to distinguish seismic signals from background noise.",
        "explore": "Explore the platform",
        "upload_title": "Analyze a Seismic Waveform",
        "upload_desc": "Upload your waveform and let the CNN model analyze its pattern.",
        "upload": "Upload waveform CSV",
        "format": "Required format: 500 rows × 2 columns. Each column represents one channel.",
        "analyze": "RUN ANALYSIS",
        "waveform": "WAVEFORM VISUALIZATION",
        "result": "CLASSIFICATION RESULT",
        "signal": "SEISMIC SIGNAL",
        "noise": "BACKGROUND NOISE",
        "confidence": "MODEL CONFIDENCE",
        "invalid": "Invalid file format. Expected exactly 500 rows and 2 columns.",
        "invalid_values": "The uploaded file contains invalid values.",
        "uploaded": "Waveform uploaded successfully.",
        "performance_title": "Model Evaluation",
        "performance_desc": "Previously recorded results on the held-out test set.",
        "matrix": "CONFUSION MATRIX",
        "actual": "Actual",
        "predicted": "Predicted",
        "about_title": "About QuakeSense",
        "about_desc": "QuakeSense is a deep learning project that classifies seismic waveforms into Signal and Noise.",
        "tech": "TECHNOLOGIES",
        "input": "MODEL INPUT",
        "dataset_name": "DATASET",
        "footer": "Built for seismic signal intelligence",
        "loading": "Analyzing waveform...",
        "error_model": "Could not load the model. Check that the model file is in the project folder.",
        "confidence_note": "Confidence is based on the model's sigmoid output.",
        "demo": "Illustrative waveform — not real seismic data.",
        "choose": "Choose a page",
        "channels": "Channels",
        "time": "Time Steps",
        "status": "MODEL STATUS",
        "ready": "READY",
        "no_file": "Upload a CSV file to start the analysis."
    },
    "AR": {
        "brand": "كويك سينس",
        "tagline": "منصة الذكاء الزلزالي",
        "overview": "الرئيسية",
        "analysis": "تحليل الإشارات",
        "performance": "أداء الموديل",
        "about": "عن المشروع",
        "welcome": "افهم الإشارات الموجودة تحت سطح الأرض.",
        "subtitle": "تصنيف الموجات الزلزالية باستخدام الذكاء الاصطناعي",
        "dataset": "عدد عينات الداتا",
        "architecture": "معمارية الموديل",
        "classes": "عدد التصنيفات",
        "accuracy": "دقة الاختبار",
        "system": "نظرة عامة على النظام",
        "system_desc": "منصة ذكاء اصطناعي تستخدم التعلم العميق للتمييز بين الإشارات الزلزالية والضوضاء.",
        "explore": "استكشفي المنصة",
        "upload_title": "تحليل إشارة زلزالية",
        "upload_desc": "ارفعي ملف الإشارة واتركي موديل CNN يحللها.",
        "upload": "ارفعي ملف الإشارة CSV",
        "format": "التنسيق المطلوب: 500 صف × عمودين، كل عمود يمثل قناة.",
        "analyze": "ابدئي التحليل",
        "waveform": "رسم الإشارة",
        "result": "نتيجة التصنيف",
        "signal": "إشارة زلزالية",
        "noise": "ضوضاء فقط",
        "confidence": "ثقة الموديل",
        "invalid": "تنسيق الملف غير صحيح. المطلوب 500 صف وعمودان بالضبط.",
        "invalid_values": "الملف يحتوي على قيم غير صالحة.",
        "uploaded": "تم رفع الإشارة بنجاح.",
        "performance_title": "تقييم الموديل",
        "performance_desc": "النتائج المسجلة سابقًا على مجموعة الاختبار.",
        "matrix": "مصفوفة الالتباس",
        "actual": "التصنيف الحقيقي",
        "predicted": "توقع الموديل",
        "about_title": "عن QuakeSense",
        "about_desc": "مشروع تعلم عميق لتصنيف الموجات الزلزالية إلى إشارات وضوضاء.",
        "tech": "التقنيات المستخدمة",
        "input": "مدخلات الموديل",
        "dataset_name": "الداتا",
        "footer": "منصة لتحليل الإشارات الزلزالية",
        "loading": "جاري تحليل الإشارة...",
        "error_model": "تعذر تحميل الموديل. تأكدي من وجود ملف الموديل داخل فولدر المشروع.",
        "confidence_note": "نسبة الثقة محسوبة من ناتج طبقة Sigmoid.",
        "demo": "رسم توضيحي فقط — ليس بيانات زلزالية حقيقية.",
        "choose": "اختاري الصفحة",
        "channels": "القنوات",
        "time": "القراءات الزمنية",
        "status": "حالة الموديل",
        "ready": "جاهز",
        "no_file": "ارفعي ملف CSV لبدء التحليل."
    }
}

txt = T[lang]

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Cairo:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 15% 5%, rgba(0, 190, 220, 0.12), transparent 32%),
        radial-gradient(ellipse at 90% 35%, rgba(25, 90, 180, 0.13), transparent 35%),
        #07111F;
    color: #E8F3FF;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101F33, #091525);
    border-right: 1px solid rgba(62, 196, 220, 0.18);
}

[data-testid="stSidebar"] * {
    color: #DCEBFA;
}

h1, h2, h3 {
    color: #F0F7FF !important;
    font-weight: 750 !important;
}

p, label {
    color: #A9BED2;
}

.hero {
    background:
        linear-gradient(115deg, rgba(11, 36, 58, .98), rgba(12, 28, 49, .91)),
        radial-gradient(circle at 90% 20%, #00C9D8, transparent);
    border: 1px solid rgba(58, 211, 230, .28);
    border-radius: 22px;
    padding: 38px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 15px 55px rgba(0, 0, 0, .25);
}

.hero:after {
    content: "〰";
    position: absolute;
    right: 30px;
    top: 15px;
    font-size: 115px;
    color: rgba(38, 213, 231, .12);
    transform: rotate(-10deg);
}

.eyebrow {
    color: #36D5E7;
    letter-spacing: 3px;
    font-size: 11px;
    font-weight: 800;
}

.hero-title {
    font-size: clamp(30px, 4vw, 48px);
    font-weight: 800;
    color: #F5FAFF;
    margin: 15px 0 10px;
}

.hero-sub {
    color: #AFC6D9;
    font-size: 15px;
    max-width: 620px;
}

.metric {
    background: linear-gradient(145deg, #132A40, #0D1B2D);
    border: 1px solid rgba(65, 196, 219, .20);
    border-radius: 17px;
    padding: 22px;
    min-height: 130px;
    box-shadow: 0 8px 28px rgba(0,0,0,.18);
}

.metric-label {
    color: #8DA9C2;
    font-size: 12px;
    letter-spacing: 1.3px;
    font-weight: 700;
}

.metric-value {
    color: #43D9E8;
    font-size: 30px;
    font-weight: 800;
    margin-top: 13px;
}

.panel {
    background: rgba(16, 34, 53, .88);
    border: 1px solid rgba(80, 170, 205, .18);
    border-radius: 18px;
    padding: 25px;
    margin: 12px 0;
}

.accent {
    color: #38D7E7;
}

.stButton > button {
    background: linear-gradient(100deg, #13BBD0, #36D9E8);
    color: #041521;
    border: 0;
    border-radius: 10px;
    padding: 11px 22px;
    font-weight: 800;
    transition: .25s ease;
}

.stButton > button:hover {
    box-shadow: 0 0 22px rgba(37, 211, 230, .4);
    transform: translateY(-2px);
    color: #041521;
}

div[data-testid="stFileUploader"] {
    background: rgba(17, 39, 59, .7);
    border: 1px dashed #2EBBD1;
    border-radius: 15px;
    padding: 12px;
}

hr {
    border-color: rgba(91, 174, 207, .18);
}

[data-testid="stMetric"] {
    background: #11253A;
    border: 1px solid #23445D;
    padding: 15px;
    border-radius: 13px;
}

.footer {
    color: #638198;
    text-align: center;
    padding: 25px;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# MODEL LOADER
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

# ==========================================
# WAVEFORM CHART
# ==========================================

def waveform_chart(data, title):

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=data[:, 0],
        mode="lines",
        name="Channel 0",
        line=dict(color="#35D6E8", width=1.7)
    ))

    fig.add_trace(go.Scatter(
        y=data[:, 1],
        mode="lines",
        name="Channel 1",
        line=dict(color="#FF9D55", width=1.5)
    ))

    fig.update_layout(
        title=title,
        height=380,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(9,23,39,0.8)",
        font=dict(color="#C7DCEC"),
        margin=dict(l=15, r=15, t=55, b=15),
        xaxis_title="Time Steps",
        yaxis_title="Amplitude",
        legend=dict(orientation="h", y=1.12)
    )

    return fig

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#43D9E8;'>◈ QUAKESENSE</h2>",
        unsafe_allow_html=True
    )

    st.caption(txt["tagline"])

    st.markdown("---")

    new_lang = st.selectbox(
        "LANGUAGE / اللغة",
        ["EN", "AR"],
        index=0 if lang == "EN" else 1,
        format_func=lambda x: "English" if x == "EN" else "العربية"
    )

    if new_lang != lang:
        st.session_state.language = new_lang
        st.rerun()

    st.markdown("---")

    pages = [
        txt["overview"],
        txt["analysis"],
        txt["performance"],
        txt["about"]
    ]

    page = st.radio(
        txt["choose"],
        pages,
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        f"""
        <div style='padding:12px;background:#10283A;border-radius:12px;'>
        <div style='color:#7FA2BA;font-size:11px;'>{txt["status"]}</div>
        <div style='color:#42D9E8;font-weight:800;margin-top:6px;'>● {txt["ready"]}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("CNN • TensorFlow • SeisTask")

# ==========================================
# HEADER
# ==========================================

st.markdown(
    f"""
    <div style='display:flex;justify-content:space-between;align-items:center;'>
      <div class='eyebrow'>{txt["tagline"]}</div>
      <div style='color:#43D9E8;font-size:12px;'>● AI PLATFORM</div>
    </div>
    """,
    unsafe_allow_html=True
)

# ==========================================
# DASHBOARD
# ==========================================

if page == txt["overview"]:

    st.markdown(
        f"""
        <div class='hero'>
          <div class='eyebrow'>INTELLIGENT SEISMIC ANALYSIS</div>
          <div class='hero-title'>{txt["welcome"]}</div>
          <div class='hero-sub'>{txt["subtitle"]}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    cols = st.columns(4)

    metrics = [
        (txt["dataset"], "102,060"),
        (txt["architecture"], "CNN"),
        (txt["classes"], "02"),
        (txt["accuracy"], "90%")
    ]

    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
                <div class='metric'>
                  <div class='metric-label'>{label}</div>
                  <div class='metric-value'>{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class='panel'>
          <div class='eyebrow'>ABOUT THE SYSTEM</div>
          <h3>{txt["system"]}</h3>
          <p>{txt["system_desc"]}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Illustrative waveform, not real data
    x = np.linspace(0, 12, 500)

    demo = np.column_stack([
        np.sin(x * 4) * np.exp(-((x - 6) ** 2) / 12),
        np.cos(x * 3.5) * np.exp(-((x - 6) ** 2) / 12)
    ])

    st.markdown(f"### {txt['waveform']}")

    st.plotly_chart(
        waveform_chart(demo, "Illustrative Seismic Waveform"),
        use_container_width=True
    )

    st.caption(txt["demo"])

# ==========================================
# SIGNAL ANALYSIS
# ==========================================

elif page == txt["analysis"]:

    st.markdown(
        f"""
        <div class='hero'>
          <div class='eyebrow'>CNN SIGNAL CLASSIFIER</div>
          <div class='hero-title'>{txt["upload_title"]}</div>
          <div class='hero-sub'>{txt["upload_desc"]}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(f"**{txt['format']}**")

    uploaded = st.file_uploader(
        txt["upload"],
        type=["csv"],
        help=txt["format"]
    )

    if uploaded is None:
        st.info(txt["no_file"])

    else:
        try:
            df = pd.read_csv(
                uploaded,
                header=None
            )

            data = df.to_numpy(dtype=np.float32)

            if data.shape != (500, 2):
                st.error(txt["invalid"])

            elif not np.isfinite(data).all():
                st.error(txt["invalid_values"])

            else:
                st.success(txt["uploaded"])

                st.markdown(f"### {txt['waveform']}")

                st.plotly_chart(
                    waveform_chart(data, "Uploaded Seismic Waveform"),
                    use_container_width=True
                )

                if st.button(txt["analyze"], use_container_width=True):

                    with st.spinner(txt["loading"]):

                        try:
                            model = load_model()

                            model_input = np.expand_dims(data, axis=0)

                            raw_prediction = float(
                                model.predict(
                                    model_input,
                                    verbose=0
                                )[0][0]
                            )

                            # Dataset label mapping:
                            # 1 = Signal
                            # 0 = Noise

                            if raw_prediction >= 0.5:
                                result = txt["signal"]
                                confidence = raw_prediction * 100
                                color = "#35D6E8"
                            else:
                                result = txt["noise"]
                                confidence = (1 - raw_prediction) * 100
                                color = "#FF9D55"

                            st.markdown("---")

                            st.markdown(
                                f"""
                                <div class='panel' style='text-align:center;'>
                                  <div class='eyebrow'>{txt["result"]}</div>
                                  <h1 style='color:{color};font-size:38px;'>
                                  {result}
                                  </h1>
                                  <div style='font-size:13px;color:#9FB8CC;'>
                                  {txt["confidence"]}
                                  </div>
                                  <div style='font-size:38px;font-weight:800;color:{color};'>
                                  {confidence:.2f}%
                                  </div>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            st.caption(txt["confidence_note"])

                        except Exception as e:
                            st.error(f"{txt['error_model']} {e}")

        except Exception as e:
            st.error(f"Could not read CSV: {e}")

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == txt["performance"]:

    st.markdown(f"## {txt['performance_title']}")
    st.write(txt["performance_desc"])

    c1, c2, c3 = st.columns(3)

    c1.metric("Test Accuracy", "90%")
    c2.metric("Signal F1-score", "0.90")
    c3.metric("Noise F1-score", "0.90")

    st.markdown("---")
    st.markdown(f"### {txt['matrix']}")

    confusion = np.array([
        [6719, 1051],
        [514, 7256]
    ])

    fig = go.Figure(
        data=go.Heatmap(
            z=confusion,
            x=["Noise", "Signal"],
            y=["Noise", "Signal"],
            text=confusion,
            texttemplate="%{text}",
            colorscale=[
                [0, "#10283F"],
                [0.5, "#087F9B"],
                [1, "#35D6E8"]
            ],
            showscale=False
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title=txt["predicted"],
        yaxis_title=txt["actual"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "These are previously recorded test results."
    )

# ==========================================
# ABOUT
# ==========================================

elif page == txt["about"]:

    st.markdown(f"## {txt['about_title']}")

    st.markdown(
        f"""
        <div class='hero'>
          <div class='eyebrow'>ABOUT THE PROJECT</div>
          <div class='hero-title'>QUAKESENSE</div>
          <div class='hero-sub'>{txt["about_desc"]}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    a, b = st.columns(2)

    with a:
        st.markdown(
            f"""
            <div class='panel'>
              <h3>{txt["tech"]}</h3>
              <p>Python</p>
              <p>TensorFlow / Keras</p>
              <p>Convolutional Neural Network</p>
              <p>Streamlit</p>
              <p>Plotly</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with b:
        st.markdown(
            f"""
            <div class='panel'>
              <h3>{txt["input"]}</h3>
              <p>500 Time Steps</p>
              <p>2 Channels</p>
              <p>Binary Classification</p>
              <h3>{txt["dataset_name"]}</h3>
              <p>SeisTask</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ==========================================
# FOOTER
# ==========================================

st.markdown(
    f"<div class='footer'>◈ QUAKESENSE — {txt['footer']} ◈</div>",
    unsafe_allow_html=True
)