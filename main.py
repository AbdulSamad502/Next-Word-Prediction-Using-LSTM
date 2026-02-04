import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Input

# ✅ Load dataset from data.txt
with open("data.txt", "r", encoding="utf-8") as file:
    faqs = file.read()

# Tokenizer
tokenizer = Tokenizer()
tokenizer.fit_on_texts([faqs])

# Create input sequences
input_sequence = []
for sentence in faqs.split('\n'):
    tokenize = tokenizer.texts_to_sequences([sentence])[0]

    for i in range(1, len(tokenize)):
        n_gram = tokenize[:i+1]
        input_sequence.append(n_gram)

# Padding
max_length = max([len(x) for x in input_sequence])

padded_input = pad_sequences(input_sequence, maxlen=max_length, padding='pre')

x = padded_input[:, :-1]
y = padded_input[:, -1]

# One-hot encoding
y = to_categorical(y, num_classes=len(tokenizer.word_index) + 1)

# Model
model = Sequential([
    Input(shape=(max_length - 1,)),
    Embedding(input_dim=len(tokenizer.word_index) + 1,
              output_dim=100),
    LSTM(150),
    Dense(len(tokenizer.word_index) + 1, activation="softmax")
])

model.compile(loss='categorical_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

# Training
model.fit(x, y, epochs=100)

# Prediction
text = "what is the price"

for i in range(13):
    token_text = tokenizer.texts_to_sequences([text])[0]
    padded_token_inp = pad_sequences([token_text],
                                     maxlen=max_length - 1,
                                     padding='pre')

    predicted_index = np.argmax(model.predict(padded_token_inp), axis=-1)[0]

    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            text += " " + word
            print(text)
            break
