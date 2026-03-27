import numpy as np
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

nltk.download('stopwords')
df = pd.read_csv("cyberbullying_data.csv")

stop_words = set(stopwords.words('english'))
df['clean_text'] = df['text'].apply(lambda x: " ".join([w for w in re.sub(r'[^a-zA-Z]', ' ', x.lower()).split() if w not in stop_words]))

tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(df['clean_text'])

X = pad_sequences(tokenizer.texts_to_sequences(df['clean_text']), maxlen=100)
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = Sequential([
    Embedding(10000, 128, input_length=100),
    LSTM(64),
    Dropout(0.5),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.2)

print(model.evaluate(X_test, y_test))
