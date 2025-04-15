#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fake news detection
LSTM model
"""

import numpy as np
import pickle
from tensorflow.keras.models import Sequential, save_model
from tensorflow.keras.layers import Dense, LSTM, Embedding
from tensorflow.keras.preprocessing import sequence
from collections import Counter
import os
import getEmbeddings
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# Suppress oneDNN warning
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

top_words = 5000
epoch_num = 5
batch_size = 64

def plot_cmat(yte, ypred):
    """Plot confusion matrix using Seaborn"""
    cm = confusion_matrix(yte, ypred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

# Read the text data
if not all(os.path.isfile(f) for f in ['./xtr_shuffled.npy', './xte_shuffled.npy', 
                                      './ytr_shuffled.npy', './yte_shuffled.npy']):
    getEmbeddings.clean_data()

# Load data with allow_pickle=True
xtr = np.load('./xtr_shuffled.npy', allow_pickle=True)
xte = np.load('./xte_shuffled.npy', allow_pickle=True)
y_train = np.load('./ytr_shuffled.npy', allow_pickle=True)
y_test = np.load('./yte_shuffled.npy', allow_pickle=True)

# Vocabulary processing
cnt = Counter()
x_train = []
for x in xtr:
    tokens = x.split()
    x_train.append(tokens)
    cnt.update(tokens)

# Create word bank
word_bank = {word: i+1 for i, (word, _) in enumerate(cnt.most_common(top_words))}

# Encode and filter training data
x_train = [
    [word_bank[word] for word in doc if word in word_bank]
    for doc in x_train
]
# Remove short sequences
x_train, y_train = zip(*[(doc, label) for doc, label in zip(x_train, y_train) if len(doc) > 10])

# Process test data
x_test = [
    [word_bank[word] for word in doc.split() if word in word_bank]
    for doc in xte
]

# Padding sequences
max_review_length = 500
X_train = sequence.pad_sequences(x_train, maxlen=max_review_length, padding='post')
X_test = sequence.pad_sequences(x_test, maxlen=max_review_length, padding='post')

# Convert labels to arrays
y_train = np.array(y_train)
y_test = np.array(y_test)

# Create and train model
embedding_vector_length = 32
model = Sequential([
    Embedding(top_words + 2, embedding_vector_length, input_length=max_review_length),
    LSTM(100),
    Dense(1, activation='sigmoid')
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

history = model.fit(X_train, y_train, 
                   validation_data=(X_test, y_test),
                   epochs=epoch_num, 
                   batch_size=batch_size)

# Evaluation
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {accuracy:.2%}")

# Save model and preprocessing artifacts
model.save("lstm_model.h5")
with open('lstm_preprocessor.pkl', 'wb') as f:
    pickle.dump({
        'word_bank': word_bank,
        'max_length': max_review_length,
        'top_words': top_words
    }, f)

# Predictions and plotting
y_pred = (model.predict(X_test) > 0.5).astype("int32")
plot_cmat(y_test, y_pred)