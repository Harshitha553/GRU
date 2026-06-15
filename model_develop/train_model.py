import pandas as pd
import pickle

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Embedding,
    GRU,
    Dense,
    Dropout
)

df = pd.read_csv(
    "datasets/IMDB_Dataset.csv"
)

df["sentiment"] = df["sentiment"].map(
    {
        "positive":1,
        "negative":0
    }
)

X = df["review"]
y = df["sentiment"]

tokenizer = Tokenizer(
    num_words=10000
)

tokenizer.fit_on_texts(X)

with open(
    "tokenizer.pkl",
    "wb"
) as f:
    pickle.dump(tokenizer, f)

X = tokenizer.texts_to_sequences(X)

MAX_LEN = 200

X = pad_sequences(
    X,
    maxlen=MAX_LEN
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Sequential()

model.add(
    Embedding(
        input_dim=10000,
        output_dim=128
    )
)

model.add(
    GRU(
        64
    )
)

model.add(
    Dropout(0.3)
)

model.add(
    Dense(
        1,
        activation='sigmoid'
    )
)

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=5,
    batch_size=64
)

model.save(
    "gru_model.keras"
)

with open(
    "history.pkl",
    "wb"
) as f:
    pickle.dump(
        history.history,
        f
    )

print("GRU Model Saved Successfully")