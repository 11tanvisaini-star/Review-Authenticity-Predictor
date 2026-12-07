import streamlit as st
import pandas as pd
import json
import os
from src.predict import ReviewPredictor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'reviews.csv')
METRICS_PATH = os.path.join(MODELS_DIR, 'metrics.json')

@st.cache_resource
def load_predictor():
    model_path = os.path.join(MODELS_DIR, 'fake_review_model.pkl')
    vectorizer_path = os.path.join(MODELS_DIR, 'tfidf_vectorizer.pkl')
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            return ReviewPredictor(model_dir=MODELS_DIR)
        except Exception:
            pass
    if os.path.exists(DATA_PATH):
        from src.train import main as train_models
        train_models()
        return ReviewPredictor(model_dir=MODELS_DIR)
    return None

@st.cache_data
def load_dataset():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            return json.load(f)
    return None
