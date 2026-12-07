import streamlit as st
import pandas as pd
import plotly.express as px
from src.utils import load_metrics

st.set_page_config(page_title="Model Performance", page_icon="⚙️", layout="wide")

st.title("⚙️ Model Performance Analytics")
st.markdown("Detailed breakdown of the underlying ML models' evaluation metrics.")
st.markdown("---")

metrics = load_metrics()

if metrics is None:
    st.error("Metrics not found. Please train the model first.")
else:
    results = metrics['results']
    best_model_name = metrics['best_model']
    
    st.markdown(f"### 🏆 Selected Champion Model: **{best_model_name}**")
    st.markdown("The system dynamically selected this model because it achieved the highest F1-Score on the hold-out test set.")
    
    # Prepare dataframe for bar chart
    acc_data = []
    for model_name, data in results.items():
        acc_data.append({
            'Model': model_name,
            'Accuracy': data['Accuracy'] * 100,
            'Precision': data['Precision'] * 100,
            'Recall': data['Recall'] * 100,
            'F1-Score': data['F1-Score'] * 100
        })
    
    metrics_df = pd.DataFrame(acc_data)
    
    # Overall comparison chart
    st.markdown("#### Algorithm Comparison")
    df_melted = metrics_df.melt(id_vars='Model', var_name='Metric', value_name='Score (%)')
    
    fig = px.bar(
        df_melted, 
        x='Model', 
        y='Score (%)', 
        color='Metric', 
        barmode='group',
        color_discrete_sequence=['#38BDF8', '#818CF8', '#34D399', '#F472B6']
    )
    fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC')
    
    min_score = df_melted['Score (%)'].min()
    fig.update_yaxes(range=[max(0, min_score - 10), 100])
    st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    st.markdown("### Detailed Metrics by Model")
    
    # Create tabs for each model
    tabs = st.tabs(list(results.keys()))
    
    for i, (model_name, data) in enumerate(results.items()):
        with tabs[i]:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{data['Accuracy']*100:.2f}%")
            c2.metric("Precision", f"{data['Precision']*100:.2f}%")
            c3.metric("Recall", f"{data['Recall']*100:.2f}%")
            c4.metric("F1-Score", f"{data['F1-Score']*100:.2f}%")
            
            st.markdown("<br>", unsafe_allow_html=True)
            row1, row2 = st.columns([1, 2])
            
            with row1:
                st.markdown("#### Confusion Matrix")
                cm = data['Confusion Matrix']
                # cm format is [[TN, FP], [FN, TP]] for binary
                # Labels: 0 (Genuine), 1 (Fake)
                z = [[cm[0][0], cm[0][1]], [cm[1][0], cm[1][1]]]
                x = ['Pred: Genuine', 'Pred: Fake']
                y = ['True: Genuine', 'True: Fake']
                
                fig_cm = px.imshow(
                    z,
                    x=x,
                    y=y,
                    text_auto=True,
                    color_continuous_scale='Blues',
                    aspect='auto',
                )
                fig_cm.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F8FAFC',
                    margin=dict(t=10, l=10, b=10, r=10),
                    xaxis_title="",
                    yaxis_title="",
                )
                st.plotly_chart(fig_cm, width='stretch')
                
            with row2:
                if 'Classification Report' in data:
                    st.markdown("#### Classification Report")
                    cr = data['Classification Report']
                    cr_df = pd.DataFrame(cr).transpose()
                    # format percentages
                    for col in ['precision', 'recall', 'f1-score']:
                        if col in cr_df.columns:
                            cr_df[col] = (cr_df[col] * 100).round(2).astype(str) + '%'
                            
                    st.dataframe(cr_df, width='stretch')
                else:
                    st.info("Classification report not generated for this model run.")
