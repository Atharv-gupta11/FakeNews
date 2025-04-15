#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fake news detection - Doc2Vec Processing Module
"""

import numpy as np
import re
import string
import pandas as pd
import pickle
from gensim.models import Doc2Vec
from gensim.models.doc2vec import TaggedDocument
from gensim import utils
from nltk.corpus import stopwords

# Constants
CLEAN_PATTERN = r"[^A-Za-z0-9^,!.\/'+-=]"

def textClean(text):
    """Text cleaning with consistent pattern"""
    text = re.sub(CLEAN_PATTERN, " ", text)
    text = text.lower().split()
    stops = set(stopwords.words("english"))
    text = [w for w in text if w not in stops]
    return " ".join(text)

def cleanup(text):
    """Full text preprocessing pipeline"""
    cleaned = textClean(text)
    return cleaned.translate(str.maketrans("", "", string.punctuation))

def constructLabeledSentences(data):
    """Create TaggedDocuments for Doc2Vec training"""
    return [
        TaggedDocument(utils.to_unicode(row).split(), [f'Text_{idx}'])
        for idx, row in data.items()
    ]

def getEmbeddings(path, vector_dimension=300):
    """Main processing function with artifact saving"""
    # Load and clean data
    data = pd.read_csv(path)
    data = data[data['text'].notna()].reset_index(drop=True)
    data['text'] = data['text'].apply(cleanup)

    # Create and train Doc2Vec model
    sentences = constructLabeledSentences(data['text'])
    model = Doc2Vec(
        min_count=1,
        window=5,
        vector_size=vector_dimension,
        sample=1e-4,
        negative=5,
        workers=7,
        epochs=10,
        seed=1
    )
    model.build_vocab(sentences)
    model.train(sentences, total_examples=model.corpus_count, epochs=model.epochs)

    # Save critical artifacts
    model.save("doc2vec_model.model")
    with open('stopwords.pkl', 'wb') as f:
        pickle.dump(set(stopwords.words("english")), f)
    with open('cleaning_params.pkl', 'wb') as f:
        pickle.dump({
            'text_clean_pattern': CLEAN_PATTERN,
            'punctuation': string.punctuation
        }, f)

    # Generate and save splits
    train_size = int(0.8 * len(data))
    return (
        np.asarray([model.dv[f'Text_{i}'] for i in range(train_size)]),
        np.asarray([model.dv[f'Text_{i}'] for i in range(train_size, len(data))]),
        data['label'].values[:train_size],
        data['label'].values[train_size:]
    )

def clean_data():
    """Create shuffled dataset splits"""
    data = pd.read_csv('datasets/train.csv')
    data = data[data['text'].notna()].reset_index(drop=True)
    data['text'] = data['text'].apply(cleanup)
    data = data.sample(frac=1).reset_index(drop=True)

    train_size = int(0.8 * len(data))
    splits = (
        data['text'].values[:train_size],
        data['text'].values[train_size:],
        data['label'].values[:train_size],
        data['label'].values[train_size:]
    )
    
    np.save('xtr_shuffled.npy', splits[0])
    np.save('xte_shuffled.npy', splits[1])
    np.save('ytr_shuffled.npy', splits[2])
    np.save('yte_shuffled.npy', splits[3])

if __name__ == "__main__":
    # Run full processing pipeline
    _ = getEmbeddings("datasets/train.csv")
    clean_data()