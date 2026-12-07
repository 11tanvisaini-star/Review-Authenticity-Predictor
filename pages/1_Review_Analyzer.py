import streamlit as st
from src.utils import load_predictor

st.set_page_config(page_title="Review Analyzer", page_icon="📝", layout="wide")

st.title("📝 Review Analyzer")
st.markdown("Analyze individual reviews for authenticity and sentiment.")
st.markdown("---")

predictor = load_predictor()

if predictor is None:
    st.error("ML Model not loaded. Please ensure training is complete.")
else:
    def set_example_text(example_text):
        st.session_state.review_input = example_text

    # Top section: Input
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_input = st.text_area(
            "Enter Review Text", 
            height=200, 
            placeholder="Paste a product or service review here to analyze its authenticity and sentiment...",
            key="review_input"
        )
        
        c1, c2, c3 = st.columns([1, 1, 2])
        analyze_btn = c1.button("Analyze Review", type="primary", width='stretch')
        
    with col2:
        st.markdown("#### Try an Example")
        st.info("Select an example to quickly test the system.")
        st.button(
            "Example: Genuine (Positive)",
            on_click=set_example_text,
            args=("I recently purchased this blender and I'm very happy. It works perfectly for my morning smoothies. The build quality is decent for the price.",),
        )
        st.button(
            "Example: Suspicious (Overly promotional)",
            on_click=set_example_text,
            args=("Wow!!! This is absolutely the most amazing life changing product ever created in the history of the universe! You MUST buy it right now, it cured all my problems instantly! 100% perfect!",),
        )

    # Bottom section: Results
    if analyze_btn and user_input.strip():
        with st.spinner("Running NLP pipeline and ML models..."):
            result = predictor.predict(user_input)
            
        st.markdown("---")
        st.markdown("### Analysis Results")
        
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.markdown("#### Authenticity Prediction")
            
            # Custom styled metric box based on prediction
            if result['prediction'] == 'Genuine':
                bg_color = "rgba(52, 211, 153, 0.1)"
                border_color = "#34D399"
                text_color = "#34D399"
            else:
                bg_color = "rgba(248, 113, 113, 0.1)"
                border_color = "#F87171"
                text_color = "#F87171"
                
            st.markdown(f"""
            <div style="background-color: {bg_color}; border: 1px solid {border_color}; padding: 20px; border-radius: 8px; text-align: center;">
                <h2 style="color: {text_color}; margin: 0;">{result['prediction'].upper()}</h2>
                <p style="margin-top: 10px; color: #94A3B8;">Model Confidence: {result['confidence']*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Explainability
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("Prediction Explanation"):
                st.write("""
                **How this works:**
                The model compares the textual structure, vocabulary, and n-grams of this review against a dataset of known human-written and computer-generated reviews. 
                
                *Note: A 'Fake' classification indicates linguistic patterns commonly found in computer-generated or deceptive reviews, but is an estimate, not definitive proof.*
                """)
                
        with res_col2:
            st.markdown("#### Sentiment & Text Stats")
            
            # Sentiment
            sentiment = result['sentiment']
            emoji = "😊" if sentiment == 'Positive' else "😠" if sentiment == 'Negative' else "😐"
            
            st.markdown(f"""
            <div style="background-color: #1E293B; border: 1px solid #334155; padding: 20px; border-radius: 8px;">
                <h4 style="margin-top: 0; color: #F8FAFC;">Sentiment: {sentiment} {emoji}</h4>
                <div style="display: flex; justify-content: space-between; margin-top: 15px;">
                    <div><span style="color: #94A3B8;">Pos:</span> <span style="color: #34D399;">{result['sentiment_scores']['pos']:.2f}</span></div>
                    <div><span style="color: #94A3B8;">Neu:</span> <span style="color: #94A3B8;">{result['sentiment_scores']['neu']:.2f}</span></div>
                    <div><span style="color: #94A3B8;">Neg:</span> <span style="color: #F87171;">{result['sentiment_scores']['neg']:.2f}</span></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Stats
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Review Characteristics:**")
            word_count = len(user_input.split())
            char_count = len(user_input)
            st.write(f"- Word Count: {word_count}")
            st.write(f"- Character Count: {char_count}")
            st.write(f"- Cleaned Tokens: {len(result['cleaned_text'].split())}")
            
    elif analyze_btn:
        st.warning("Please enter a review to analyze.")
