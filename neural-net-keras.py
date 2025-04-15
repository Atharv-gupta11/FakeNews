#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fake news detection
The Keras version of neural network
"""

from getEmbeddings import getEmbeddings
import matplotlib.pyplot as plt
import numpy as np
import pickle
from tensorflow.keras import utils
from tensorflow.keras.models import Sequential, save_model
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import legacy as legacy_optimizers  # Changed import
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os

def plot_cmat(yte, ypred):
    """Plot confusion matrix using Seaborn"""
    cm = confusion_matrix(yte, ypred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

# Read the data
required_files = ['./xtr.npy', './xte.npy', './ytr.npy', './yte.npy']
if not all(os.path.isfile(f) for f in required_files):
    xtr, xte, ytr, yte = getEmbeddings("datasets/train.csv")
    np.save('./xtr', xtr.astype(np.float32))
    np.save('./xte', xte.astype(np.float32))
    np.save('./ytr', ytr.astype(np.int32))
    np.save('./yte', yte.astype(np.int32))

# Load data with proper typing
xtr = np.load('./xtr.npy').astype(np.float32)
xte = np.load('./xte.npy').astype(np.float32)
ytr = np.load('./ytr.npy').astype(np.int32)
yte = np.load('./yte.npy').astype(np.int32)

def baseline_model():
    '''Neural network with 3 hidden layers'''
    model = Sequential([
        Dense(256, input_dim=300, activation='relu', kernel_initializer='he_normal'),
        Dropout(0.3),
        Dense(256, activation='relu', kernel_initializer='he_normal'),
        Dropout(0.5),
        Dense(80, activation='relu', kernel_initializer='he_normal'),
        Dense(2, activation="softmax", kernel_initializer='glorot_uniform')
    ])

    # Use legacy SGD optimizer
    sgd = legacy_optimizers.SGD(
        learning_rate=0.01, 
        decay=1e-6, 
        momentum=0.9, 
        nesterov=True
    )
    model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
    return model

# Train the model
model = baseline_model()
model.summary()
x_train, x_test, y_train, y_test = train_test_split(xtr, ytr, test_size=0.2, random_state=42)

label_encoder = LabelEncoder()
y_train_encoded = label_encoder.fit_transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

# Save label encoder
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

encoded_y = utils.to_categorical(y_train_encoded)
encoded_y_test = utils.to_categorical(y_test_encoded)

history = model.fit(x_train, encoded_y, 
                   validation_data=(x_test, encoded_y_test),
                   epochs=20, 
                   batch_size=64)

# Save the trained model
save_model(model, 'keras_nn_model.h5')

print("Model Trained!")
score = model.evaluate(x_test, encoded_y_test, verbose=0)
print(f"\nAccuracy = {score[1]*100:.2f}%")

probabs = model.predict(x_test)
y_pred = np.argmax(probabs, axis=1)

# Draw the confusion matrix
plot_cmat(y_test_encoded, y_pred)