import streamlit as st
import pandas as pd
import plotly.express as px
from src.utils import load_predictor

st.set_page_config(page_title="Batch Analysis", page_icon="📁", layout="wide")

st.title("📁 Batch Analysis")
st.markdown("Upload a CSV file containing multiple reviews to analyze them all at once.")
st.markdown("---")

predictor = load_predictor()

if predictor is None:
    st.error("ML Model not loaded.")
else:
    uploaded_file = st.file_uploader("Upload CSV File", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully!")
            
            # Select column
            columns = df.columns.tolist()
            text_column = st.selectbox("Select the column containing review text:", columns)
            
            if st.button("Run Batch Analysis", type="primary"):
                with st.spinner(f"Analyzing {len(df)} reviews... This may take a moment."):
                    # Run predictions
                    predictions = []
                    confidences = []
                    sentiments = []
                    
                    for text in df[text_column]:
                        # Handle NaN values
                        if pd.isna(text):
                            predictions.append('Unknown')
                            confidences.append(0.0)
                            sentiments.append('Neutral')
                            continue
                            
                        res = predictor.predict(str(text))
                        predictions.append(res['prediction'])
                        confidences.append(res['confidence'])
                        sentiments.append(res['sentiment'])
                        
                    # Add results to dataframe
                    df['Predicted_Class'] = predictions
                    df['Confidence'] = confidences
                    df['Sentiment'] = sentiments
                    
                    st.session_state['batch_results'] = df
                    
        except Exception as e:
            st.error(f"Error reading file: {e}")
            
    # Display results if available in session state
    if 'batch_results' in st.session_state:
        st.markdown("---")
        st.subheader("Batch Analysis Results")
        
        results_df = st.session_state['batch_results']
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig1 = px.pie(
                results_df, 
                names='Predicted_Class', 
                title='Predicted Authenticity Distribution',
                color='Predicted_Class',
                color_discrete_map={'Genuine': '#34D399', 'Fake': '#F87171', 'Unknown': '#94A3B8'}
            )
            fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
            st.plotly_chart(fig1, use_container_width=True)
            
        with col2:
            fig2 = px.pie(
                results_df, 
                names='Sentiment', 
                title='Sentiment Distribution',
                color='Sentiment',
                color_discrete_map={'Positive': '#38BDF8', 'Negative': '#F87171', 'Neutral': '#94A3B8'}
            )
            fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
            st.plotly_chart(fig2, use_container_width=True)
            
        st.markdown("#### Detailed Results Table")
        st.dataframe(results_df.head(100)) # Show first 100 to prevent browser lag
        if len(results_df) > 100:
            st.caption(f"Showing first 100 rows of {len(results_df)} total rows.")
            
        # Download button
        csv = results_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Complete Results (CSV)",
            data=csv,
            file_name="batch_analysis_results.csv",
            mime="text/csv",
        )
