from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

MAX_LEN = 200

def preprocess_text(text):

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    sequence = tokenizer.texts_to_sequences([text])

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN
    )

    return padded