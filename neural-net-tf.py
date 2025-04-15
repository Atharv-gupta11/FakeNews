#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fake news detection - Neural Network (TensorFlow 2.x Compatible)
"""

import numpy as np
import tensorflow as tf
from getEmbeddings import getEmbeddings
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os
from tensorflow.keras.optimizers import legacy as legacy_optimizers

# Configuration
IN_DIM = 300
CLASS_NUM = 2
LEARN_RATE = 0.0001
EPOCHS = 20
BATCH_SIZE = 64
MODEL_DIR = "tf_model"
MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "tf_nn_model.h5")

def plot_cmat(yte, ypred):
    """Plot confusion matrix using Seaborn"""
    cm = confusion_matrix(yte, ypred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

def build_model():
    """Build Keras model with TensorFlow 2.x patterns"""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(300, activation='relu', input_shape=(IN_DIM,)),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(300, activation='relu'),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(300, activation='relu'),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(CLASS_NUM, activation='softmax')
    ])
    
    optimizer = legacy_optimizers.SGD(learning_rate=LEARN_RATE)
    
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Data handling
    required_files = ['./xtr.npy', './xte.npy', './ytr.npy', './yte.npy']
    if not all(os.path.isfile(f) for f in required_files):
        xtr, xte, ytr, yte = getEmbeddings("datasets/train.csv")
        np.save('./xtr', xtr.astype(np.float32))
        np.save('./xte', xte.astype(np.float32))
        np.save('./ytr', ytr.astype(np.int32))
        np.save('./yte', yte.astype(np.int32))

    # Load data
    X_train = np.load('./xtr.npy').astype(np.float32)
    X_test = np.load('./xte.npy').astype(np.float32)
    y_train = np.load('./ytr.npy').astype(np.int32)
    y_test = np.load('./yte.npy').astype(np.int32)

    # Build and train model
    model = build_model()
    model.summary()
    
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    # Save the trained model
    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")

    # Evaluate
    print("\nFinal evaluation:")
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Test accuracy: {test_acc:.2%}")

    # Predict and plot
    y_pred = np.argmax(model.predict(X_test), axis=1)
    plot_cmat(y_test, y_pred)

if __name__ == "__main__":
    # Set TensorFlow log level
    tf.get_logger().setLevel('ERROR')
    main()