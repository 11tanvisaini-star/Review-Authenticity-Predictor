import streamlit as st
import pandas as pd
import plotly.express as px
from src.utils import load_dataset, load_metrics

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Fake Review Predictor | Dashboard",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR THEME ---
st.markdown("""
    <style>
    /* Dark navy and charcoal theme adjustments for Streamlit */
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    
    .stApp header {
        background-color: transparent !important;
    }
    
    [data-testid="stSidebar"] {
        background-color: #1E293B;
        border-right: 1px solid #334155;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: #F8FAFC !important;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    
    /* Modern Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    div[data-testid="metric-container"] label {
        color: #94A3B8 !important;
    }
    div[data-testid="metric-container"] div {
        color: #38BDF8 !important;
    }
    
    /* Custom divider */
    hr {
        border-color: #334155;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🔎 Fake Review Predictor")
st.markdown("### Intelligent Review Authenticity Analysis System")
st.markdown("---")

df = load_dataset()
metrics = load_metrics()

if df is not None and metrics is not None:
    # Top Row Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_reviews = len(df)
    fake_reviews = len(df[df['label'] == 'CG'])
    genuine_reviews = len(df[df['label'] == 'OR'])
    
    best_model_name = metrics['best_model']
    best_model_metrics = metrics['results'][best_model_name]
    accuracy = best_model_metrics['Accuracy'] * 100
    f1_score = best_model_metrics['F1-Score'] * 100
    
    col1.metric("Total Reviews (Dataset)", f"{total_reviews:,}")
    col2.metric("Fake Reviews", f"{fake_reviews:,}")
    col3.metric("Genuine Reviews", f"{genuine_reviews:,}")
    col4.metric(f"Model Accuracy ({best_model_name})", f"{accuracy:.2f}%")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Charts Row
    st.markdown("#### System Analytics")
    c1, c2 = st.columns(2)
    
    with c1:
        # Class Distribution Chart
        fig1 = px.pie(
            values=[fake_reviews, genuine_reviews], 
            names=['Fake (CG)', 'Genuine (OR)'],
            title='Dataset Class Distribution',
            color_discrete_sequence=['#38BDF8', '#818CF8'],
            hole=0.4
        )
        fig1.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#F8FAFC'
        )
        st.plotly_chart(fig1, use_container_width=True)
        
    with c2:
        # Model Comparison Chart
        model_names = list(metrics['results'].keys())
        f1_scores = [metrics['results'][m]['F1-Score'] * 100 for m in model_names]
        
        fig2 = px.bar(
            x=model_names, 
            y=f1_scores,
            title='Model Comparison (F1-Score %)',
            labels={'x': 'Algorithm', 'y': 'F1-Score (%)'},
            color=model_names,
            color_discrete_sequence=['#38BDF8', '#818CF8', '#34D399']
        )
        fig2.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#F8FAFC',
            showlegend=False
        )
        # Update y-axis to focus on upper range for better visibility if scores are high
        min_score = min(f1_scores)
        fig2.update_yaxes(range=[max(0, min_score - 5), 100])
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("""
    **Navigation:** Use the sidebar to access detailed modules:
    - **Review Analyzer:** Test individual reviews for authenticity and sentiment.
    - **Batch Analysis:** Upload CSV files to analyze thousands of reviews at once.
    - **Similarity Detection:** Find duplicate or extremely similar textual patterns.
    - **Model Performance:** Dive deep into the mathematical evaluation of the ML models.
    - **Dataset Explorer:** Explore the raw data and linguistic distributions.
    """)

else:
    st.error("⚠️ Required data or model metrics not found. Please ensure the backend training script has run successfully.")
