import streamlit as st
import pickle
import matplotlib.pyplot as plt

from backend.predictor import predict_sentiment

st.set_page_config(
    page_title="GRU Sentiment Analysis",
    layout="wide"
)

st.title(
    "Movie Review Sentiment Analysis using GRU"
)

review = st.text_area(
    "Enter Review"
)

if st.button(
    "Analyze Sentiment"
):

    sentiment, score = predict_sentiment(
        review
    )

    st.subheader(
        "Prediction Result"
    )

    st.metric(
        "Confidence",
        f"{score:.2%}"
    )

    if sentiment == "Positive":

        st.success(
            f"Sentiment: {sentiment}"
        )

    else:

        st.error(
            f"Sentiment: {sentiment}"
        )

# ============================
# TRAINING VISUALIZATIONS
# ============================

try:

    with open(
        "history.pkl",
        "rb"
    ) as f:

        history = pickle.load(f)

    st.subheader(
        "Model Performance"
    )

    col1, col2 = st.columns(2)

    with col1:

        fig1, ax1 = plt.subplots(
            figsize=(4,3)
        )

        ax1.plot(
            history["accuracy"],
            label="Train"
        )

        ax1.plot(
            history["val_accuracy"],
            label="Validation"
        )

        ax1.set_title(
            "Accuracy Curve"
        )

        ax1.legend()

        plt.tight_layout()

        st.pyplot(fig1)

    with col2:

        fig2, ax2 = plt.subplots(
            figsize=(4,3)
        )

        ax2.plot(
            history["loss"],
            label="Train"
        )

        ax2.plot(
            history["val_loss"],
            label="Validation"
        )

        ax2.set_title(
            "Loss Curve"
        )

        ax2.legend()

        plt.tight_layout()

        st.pyplot(fig2)

except:
    pass

st.subheader(
    "GRU Architecture"
)

st.info("""
Input Text
↓
Tokenizer
↓
Embedding Layer
↓
GRU Layer (64 Units)
↓
Dropout Layer
↓
Dense Layer
↓
Sentiment Output
""")