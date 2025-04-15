#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fake news detection
The SVM model
"""

from getEmbeddings import getEmbeddings
import numpy as np
from sklearn.svm import SVC
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os
import pickle

def plot_cmat(yte, ypred):
    """Plot confusion matrix using Seaborn."""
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

# Train and evaluate SVM
clf = SVC()
clf.fit(xtr, ytr)

# Save the trained model
with open('svm_model.pkl', 'wb') as f:
    pickle.dump(clf, f)

# Generate predictions
y_pred = clf.predict(xte)
accuracy = (yte == y_pred).mean() * 100
print(f"Accuracy = {accuracy:.2f}%")

# Plot confusion matrix
plot_cmat(yte, y_pred)