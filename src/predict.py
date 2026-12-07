import os
import joblib
from src.preprocessing import clean_text
from src.sentiment import SentimentAnalyzer

class ReviewPredictor:
    def __init__(self, model_dir='models'):
        self.vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
        self.model_path = os.path.join(model_dir, 'fake_review_model.pkl')
        
        self.vectorizer = joblib.load(self.vectorizer_path)
        self.model = joblib.load(self.model_path)
        self.sentiment_analyzer = SentimentAnalyzer()
        
    def predict(self, text):
        cleaned_text = clean_text(text)
        
        if not cleaned_text.strip():
            return {
                'prediction': 'Unknown',
                'confidence': 0.0,
                'sentiment': 'Neutral',
                'sentiment_scores': {'neg': 0.0, 'neu': 0.0, 'pos': 0.0, 'compound': 0.0},
                'cleaned_text': ''
            }
            
        vec = self.vectorizer.transform([cleaned_text])
        pred = self.model.predict(vec)[0]
        
        # Determine confidence/probability
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(vec)[0]
            confidence = float(max(proba))
        else:
            # Calibrated probability for models like LinearSVC without predict_proba
            try:
                dec = self.model.decision_function(vec)[0]
                import math
                # Sigmoid calibration mapping decision function to 0-1
                prob_1 = 1 / (1 + math.exp(-dec))
                prob = [1 - prob_1, prob_1]
                confidence = float(max(prob))
            except:
                confidence = 1.0
                
        label = 'Fake' if pred == 1 else 'Genuine'
        
        # Sentiment Analysis
        sentiment_result = self.sentiment_analyzer.analyze(text)
            
        return {
            'prediction': label,
            'confidence': confidence,
            'sentiment': sentiment_result['sentiment'],
            'sentiment_scores': sentiment_result['scores'],
            'cleaned_text': cleaned_text
        }
