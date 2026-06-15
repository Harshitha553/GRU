import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from backend.predictor import predict_sentiment

text = "This movie is excellent"

sentiment, score = predict_sentiment(text)

print("Sentiment:", sentiment)
print("Score:", score)