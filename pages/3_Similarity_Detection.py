import streamlit as st
from src.similarity import calculate_similarity

st.set_page_config(page_title="Similarity Detection", page_icon="🔍", layout="wide")

st.title("🔍 Similarity Detection")
st.markdown("Identify highly similar or duplicate reviews using TF-IDF cosine similarity.")
st.markdown("---")

st.markdown("""
<div style="background-color: #1E293B; border: 1px solid #334155; padding: 15px; border-radius: 8px; margin-bottom: 20px;">
    <strong>Why check similarity?</strong> Bot farms and paid review networks often reuse the same text across multiple products. 
    Finding exceptionally high cosine similarity between texts can indicate duplicated (fraudulent) efforts.
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    text1 = st.text_area("Review 1", height=200, placeholder="Paste the first review here...")

with col2:
    text2 = st.text_area("Review 2", height=200, placeholder="Paste the second review here to compare...")

if st.button("Calculate Similarity", type="primary"):
    if text1.strip() and text2.strip():
        with st.spinner("Calculating TF-IDF vectors and cosine distance..."):
            sim_score = calculate_similarity(text1, text2)
            sim_pct = sim_score * 100
            
            st.markdown("---")
            st.markdown("### Similarity Result")
            
            # Progress bar visual representation
            clamped_pct = min(100.0, max(0.0, sim_pct))
            color = "#F87171" if sim_pct > 80 else "#FBBF24" if sim_pct > 50 else "#34D399"
            
            st.markdown(f"""
            <div style="margin-top: 10px; margin-bottom: 30px;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                    <span style="font-weight: bold; color: #F8FAFC;">Cosine Similarity Score:</span>
                    <span style="font-weight: bold; color: {color};">{sim_pct:.2f}%</span>
                </div>
                <div style="width: 100%; background-color: #334155; border-radius: 4px; height: 12px;">
                    <div style="width: {clamped_pct:.2f}%; background-color: {color}; height: 12px; border-radius: 4px;"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if sim_pct > 85:
                st.error("🚨 **High Warning:** These reviews are nearly identical. This strongly indicates duplication or copy-pasting.")
            elif sim_pct > 50:
                st.warning("⚠️ **Moderate Warning:** These reviews share significant linguistic overlapping. They may share a common template.")
            else:
                st.success("✅ **Normal:** These reviews do not share significant identical structure.")
                
            st.caption("Disclaimer: Textual similarity alone does not definitively prove fraud. It is a heuristic indicator.")
    else:
        st.warning("Please provide text in both boxes to compare.")
