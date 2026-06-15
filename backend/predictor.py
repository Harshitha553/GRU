from tensorflow.keras.models import load_model
from backend.preprocess import preprocess_text

model = load_model(
    "gru_model.keras"
)

def predict_sentiment(text):

    processed = preprocess_text(text)

    prediction = model.predict(processed)

    score = prediction[0][0]

    if score > 0.5:
        return "Positive", score

    return "Negative", score