import streamlit as st
import pandas as pd
import json
import os
from src.predict import ReviewPredictor

@st.cache_resource
def load_predictor():
    if os.path.exists('models/fake_review_model.pkl') and os.path.exists('models/tfidf_vectorizer.pkl'):
        return ReviewPredictor(model_dir='models')
    return None

@st.cache_data
def load_dataset():
    if os.path.exists('data/reviews.csv'):
        return pd.read_csv('data/reviews.csv')
    return None

@st.cache_data
def load_metrics():
    if os.path.exists('models/metrics.json'):
        with open('models/metrics.json', 'r') as f:
            return json.load(f)
    return None
