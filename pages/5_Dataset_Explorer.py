import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from src.utils import load_dataset

st.set_page_config(page_title="Dataset Explorer", page_icon="📊", layout="wide")

st.title("📊 Dataset Explorer")
st.markdown("Explore the raw dataset used to train the machine learning models.")
st.markdown("---")

df = load_dataset()

if df is None:
    st.error("Dataset not found in 'data/reviews.csv'")
else:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())
    col4.metric("Exact Duplicates", df.duplicated().sum())
    
    st.markdown("---")
    
    tab1, tab2, tab3 = st.tabs(["Raw Data", "Text Statistics", "Class Distributions"])
    
    with tab1:
        st.markdown("### Data Snapshot")
        st.dataframe(df.head(100), use_container_width=True)
        st.caption("Showing the first 100 rows for performance reasons.")
        
    with tab2:
        st.markdown("### Linguistic Statistics")
        st.info("Calculating text lengths... This may take a moment.")
        
        # Take a random sample if the dataset is too huge to process lengths quickly in UI
        sample_size = min(10000, len(df))
        df_sample = df.sample(sample_size, random_state=42).copy()
        df_sample['Word_Count'] = df_sample['text_'].apply(lambda x: len(str(x).split()))
        df_sample['Char_Count'] = df_sample['text_'].apply(lambda x: len(str(x)))
        
        c1, c2 = st.columns(2)
        with c1:
            fig1 = px.histogram(
                df_sample, x="Word_Count", color="label", 
                title="Word Count Distribution by Class",
                marginal="box",
                color_discrete_sequence=['#38BDF8', '#F87171']
            )
            fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
            st.plotly_chart(fig1, use_container_width=True)
            
        with c2:
            fig2 = px.histogram(
                df_sample, x="Char_Count", color="label", 
                title="Character Count Distribution by Class",
                marginal="box",
                color_discrete_sequence=['#38BDF8', '#F87171']
            )
            fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
            st.plotly_chart(fig2, use_container_width=True)
            
    with tab3:
        st.markdown("### Categorical Breakdown")
        
        if 'category' in df.columns:
            fig3 = px.bar(
                df['category'].value_counts().reset_index(),
                x='category', y='count',
                title="Reviews by Product Category",
                color='count',
                color_continuous_scale='Blues'
            )
            fig3.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
            st.plotly_chart(fig3, use_container_width=True)
            
        if 'rating' in df.columns:
            fig4 = px.pie(
                df, names='rating',
                title="Star Rating Distribution",
                hole=0.4,
                color_discrete_sequence=px.colors.sequential.Blues_r
            )
            fig4.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
            st.plotly_chart(fig4, use_container_width=True)
