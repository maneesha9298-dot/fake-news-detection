
import streamlit as st
from src.predict import load_model, predict

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# Custom website styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1020, #171638, #102b40);
    color: #f8fafc;
}

h1, h2, h3, p, label, .stMarkdown {
    color: #f8fafc !important;
}

.main .block-container {
    max-width: 850px;
    padding-top: 3rem;
}

.hero {
    background: linear-gradient(120deg, #242052, #123b55);
    padding: 30px;
    border: 1px solid #5550a8;
    border-radius: 18px;
    text-align: center;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 36px;
}

.hero p {
    color: #c7d2fe !important;
    font-size: 16px;
}

textarea {
    background-color: #101a30 !important;
    color: white !important;
    border: 1px solid #6476a5 !important;
    border-radius: 12px !important;
}

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #0891b2);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    border: 1px solid #a5f3fc;
    color: white;
}

.result-card {
    background: #17243b;
    border: 1px solid #53658a;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #a5b4fc;
    font-size: 13px;
    margin-top: 35px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_model():
    return load_model()


st.markdown("""
<div class="hero">
    <h1>📰 Fake News Detector</h1>
    <p>AI-powered news classification using Machine Learning and NLP</p>
</div>
""", unsafe_allow_html=True)

model = get_model()

st.subheader("🔍 Analyse a News Article")

news_text = st.text_area(
    "Paste your news headline or article:",
    height=220,
    placeholder="Enter or paste your news article here..."
)

if st.button("🚀 Analyse News"):

    if not news_text.strip():
        st.warning("Please enter some news text.")

    else:
        with st.spinner("Analysing your article..."):
            label, probability = predict(model, news_text)

        if label is None:
            st.warning("Please enter meaningful news text.")

        else:
            st.markdown('<div class="result-card">', unsafe_allow_html=True)

            if label.upper() == "FAKE":
                st.error("🚨 FAKE NEWS DETECTED")
            else:
                st.success("✅ REAL NEWS DETECTED")

            st.write(f"**Model prediction:** {label}")

            if probability is not None:
                st.metric("Model probability", f"{probability:.1%}")

            st.markdown('</div>', unsafe_allow_html=True)

            st.info(
                "This classifier detects patterns learned from its training data. "
                "It does not independently verify facts. Probability is not a "
                "guarantee that the prediction is correct."
            )

st.markdown("""
<div class="footer">
    B.Tech Artificial Intelligence & Machine Learning Project<br>
    Fake News Detection using NLP and Machine Learning
</div>
""", unsafe_allow_html=True)
