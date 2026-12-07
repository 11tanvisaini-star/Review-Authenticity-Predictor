import streamlit as st

st.set_page_config(page_title="About the Project", page_icon="ℹ️", layout="wide")

st.title("ℹ️ About the Project")
st.markdown("### Fake Review Predictor: Intelligent Review Authenticity Analysis System")
st.markdown("---")

st.markdown("""
#### Problem Statement
Online reviews heavily influence consumer purchasing decisions. However, the rise of fake and computer-generated reviews has reduced the reliability of online rating systems. Identifying these fake reviews manually is nearly impossible. This project aims to automate the detection of deceptive reviews using machine learning techniques.

#### Project Objective
To develop an AI-powered system that analyzes online product or service reviews and predicts whether a review is likely to be Fake or Genuine. The system uses Natural Language Processing and Machine Learning to analyze textual patterns and linguistic features.

#### NLP Workflow
1. **Data Ingestion:** Loads the dataset.
2. **Text Cleaning:** Converts to lowercase, removes URLs, HTML tags, punctuation, and numbers.
3. **Tokenization & Stopwords:** Splits sentences into words and removes common non-informative words (using NLTK).
4. **Vectorization:** Transforms the cleaned text into numerical TF-IDF (Term Frequency-Inverse Document Frequency) vectors.
5. **Model Inference:** Passes the vector to a calibrated Machine Learning model to calculate probabilities.

#### Machine Learning Architecture
We evaluated three different algorithms:
- **Logistic Regression**
- **Multinomial Naive Bayes**
- **Linear Support Vector Machine (Calibrated)**

The system dynamically selects the model that achieved the highest F1-Score during the stratified Train-Test split phase.

#### Technologies Used
- **Backend & ML:** Python, Pandas, NumPy, Scikit-learn, NLTK, Joblib
- **Frontend:** Streamlit, Custom CSS
- **Visualization:** Plotly, Matplotlib, Seaborn

#### Limitations
- The model relies purely on textual features and might struggle with highly sophisticated, human-written fake reviews.
- It does not take into account user behavioral patterns (e.g., posting velocity, IP addresses) which are crucial for real-world fake review detection systems.
- NLP heuristics (like cosine similarity) do not definitively prove fraud on their own.

#### Future Scope
- **Deep Learning Integration:** Implementing Transformers (BERT, RoBERTa) for superior contextual understanding.
- **Multimodal Analysis:** Incorporating user profile metadata.
- **Multi-Lingual Support:** Expanding detection capabilities beyond English.
""")
