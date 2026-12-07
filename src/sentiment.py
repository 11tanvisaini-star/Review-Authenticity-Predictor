from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

def _ensure_vader():
    for candidate in ('sentiment/vader_lexicon', 'sentiment/vader_lexicon.zip'):
        try:
            nltk.data.find(candidate)
            return
        except LookupError:
            continue
    nltk.download('vader_lexicon', quiet=True)

_ensure_vader()

class SentimentAnalyzer:
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
        
    def analyze(self, text):
        if not text or not isinstance(text, str):
            return {
                'sentiment': 'Neutral',
                'scores': {'neg': 0.0, 'neu': 0.0, 'pos': 0.0, 'compound': 0.0}
            }
        
        scores = self.sia.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            sentiment = 'Positive'
        elif compound <= -0.05:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'
            
        return {
            'sentiment': sentiment,
            'scores': scores
        }
