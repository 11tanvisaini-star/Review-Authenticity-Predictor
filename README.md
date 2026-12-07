# Fake Review Predictor
### Intelligent Review Authenticity Analysis System

## Abstract
This project is an AI-powered system that analyzes online product or service reviews and predicts whether a review is likely to be Fake or Genuine. The system uses Natural Language Processing and Machine Learning to analyze textual patterns and linguistic features. The primary objective is to help identify suspicious reviews and support trust and transparency in online review systems.

## Problem Statement
Online reviews heavily influence consumer purchasing decisions. However, the rise of fake and computer-generated reviews has reduced the reliability of online rating systems. Identifying these fake reviews manually is nearly impossible. This project aims to automate the detection of deceptive reviews using machine learning techniques.

## Objectives
- To build a machine learning model capable of distinguishing between real and fake reviews.
- To implement text preprocessing and NLP techniques for feature extraction.
- To compare different traditional machine learning algorithms (Logistic Regression, Naive Bayes, Linear SVM).
- To develop an interactive dashboard for predicting the authenticity of any given review text.
- To provide sentiment analysis and similarity checking functionalities.

## Technologies Used
- **Python**: Core programming language.
- **Pandas & NumPy**: Data manipulation and numerical operations.
- **Scikit-learn**: Machine learning model training and evaluation.
- **NLTK**: Natural Language Processing.
- **Plotly, Matplotlib & Seaborn**: Data visualization.
- **Streamlit**: Web application framework for the dashboard.
- **Joblib**: Model serialization.

## Project Architecture
1. **Dataset**: A labeled public dataset containing `CG` (Computer-Generated / Fake) and `OR` (Original / Genuine) reviews.
2. **Preprocessing Pipeline**: Converts text to lowercase, removes URLs, HTML tags, punctuation, numbers, and stopwords.
3. **Vectorization**: Uses TF-IDF (Term Frequency-Inverse Document Frequency).
4. **Model Training**: Evaluates Logistic Regression, Multinomial Naive Bayes, and Linear SVM to find the best performing model based on F1-score.
5. **Inference / Application**: Streamlit app loads the saved model and vectorizer for real-time predictions.

## How to Run Locally

This project is strictly configured for local execution.

1. **Install the required dependencies:**
   Ensure Python 3.8+ is installed.
   ```bash
   pip install -r requirements.txt
   ```

2. **Download NLTK Data:**
   Run the following in your Python environment:
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   nltk.download('vader_lexicon')
   ```

3. **Train the models (if not already trained):**
   Ensure `data/reviews.csv` exists. Then run:
   ```bash
   cd src
   python train.py
   cd ..
   ```
   This will generate the `.pkl` files and `metrics.json` in the `models/` directory.

4. **Start the Streamlit Application:**
   Run this from the root `Fake-Review-Predictor` directory:
   ```bash
   python -m streamlit run app.py
   ```

5. **Open the Dashboard:**
   Navigate to `http://localhost:8501` in your web browser.

## Limitations
- The model relies purely on textual features and might struggle with highly sophisticated human-written fake reviews.
- It does not take into account user behavioral patterns (e.g., posting velocity, IP addresses).
- The dataset used for training may be domain-specific.

## Future Scope
- **Deep Learning**: Implementing LSTM or BERT models for better context understanding.
- **Behavioral Data**: Integrating user profile metadata (number of reviews, rating variance) into the model.
- **Multi-Lingual Support**: Expanding the model to detect fake reviews in languages other than English.
