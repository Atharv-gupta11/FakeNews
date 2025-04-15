#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import numpy as np
import tensorflow as tf
import pickle
from gensim.models import Doc2Vec
from tensorflow.keras.preprocessing.sequence import pad_sequences

class FakeNewsDetector:
    def __init__(self):
        # Load all artifacts
        self.doc2vec_model = Doc2Vec.load("doc2vec_model.model")
        self.stopwords = pickle.load(open("stopwords.pkl", "rb"))
        self.cleaning_params = pickle.load(open("cleaning_params.pkl", "rb"))
        
        # Load models
        self.models = {
            'Naive Bayes': pickle.load(open("naive_bayes_model.pkl", "rb")),
            'SVM': pickle.load(open("svm_model.pkl", "rb")),
            'LSTM': tf.keras.models.load_model("lstm_model.h5"),
            'TF Neural Net': tf.keras.models.load_model("tf_model/tf_nn_model.h5")
        }
        
        # LSTM preprocessing tools
        lstm_preprocessor = pickle.load(open("lstm_preprocessor.pkl", "rb"))
        self.word_bank = lstm_preprocessor['word_bank']
        self.max_length = lstm_preprocessor['max_length']

    def preprocess_text(self, text):
        """Clean text identically to training"""
        # Step 1: Remove special characters
        text = re.sub(self.cleaning_params['text_clean_pattern'], " ", text)
        
        # Step 2: Lowercase and split
        text = text.lower().split()
        
        # Step 3: Remove stopwords
        text = [w for w in text if w not in self.stopwords]
        
        # Step 4: Remove punctuation
        return " ".join(text).translate(
            str.maketrans("", "", self.cleaning_params['punctuation'])
        )

    def predict(self, text):
        """Make predictions with all models"""
        # Get Doc2Vec embedding
        cleaned_text = self.preprocess_text(text)
        embedding = self.doc2vec_model.infer_vector(cleaned_text.split())
        
        # Prepare for LSTM
        lstm_tokens = [self.word_bank.get(word, 0) for word in cleaned_text.split()]
        lstm_input = pad_sequences([lstm_tokens], maxlen=self.max_length, padding='post')
        
        # Generate predictions
        return {
            'Naive Bayes': self.models['Naive Bayes'].predict([embedding])[0],
            'SVM': self.models['SVM'].predict([embedding])[0],
            'LSTM': int(self.models['LSTM'].predict(lstm_input)[0][0] > 0.5),
            'TF Neural Net': int(np.argmax(
                self.models['TF Neural Net'].predict(embedding.reshape(1, -1))  # Fixed line
            ))
        }

if __name__ == "__main__":
    detector = FakeNewsDetector()
    news_text = input("Enter news text to analyze:\n")
    
    predictions = detector.predict(news_text)
    print("\nModel Predictions (1=Fake, 0=Real):")
    for model, pred in predictions.items():
        print(f"{model}: {pred}")
    
    # Majority vote
    final_pred = "Fake" if sum(predictions.values()) >= 2 else "Real"
    print(f"\nFinal Verdict: {final_pred} News")