import os
import json
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from preprocessing import clean_text

def main():
    print("Loading data...")
    df = pd.read_csv('../data/reviews.csv')
    df = df.dropna(subset=['text_', 'label'])
    
    print("Preprocessing texts...")
    df['clean_text'] = df['text_'].apply(clean_text)
    df['target'] = df['label'].map({'CG': 1, 'OR': 0})
    
    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(df['clean_text'], df['target'], test_size=0.2, stratify=df['target'], random_state=42)
    
    print("Vectorizing...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Use CalibratedClassifierCV for LinearSVC to get predict_proba support
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Multinomial Naive Bayes': MultinomialNB(),
        'Linear SVM': CalibratedClassifierCV(LinearSVC(dual=False), cv=3)
    }
    
    results = {}
    best_model_name = ""
    best_f1 = 0
    best_model = None
    
    print("Training models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        cm = confusion_matrix(y_test, y_pred).tolist()
        report = classification_report(y_test, y_pred, target_names=['Genuine', 'Fake'], output_dict=True)
        
        results[name] = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'Confusion Matrix': cm,
            'Classification Report': report
        }
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            
    print(f"Best model selected: {best_model_name} with F1: {best_f1:.4f}")
    
    os.makedirs('../models', exist_ok=True)
    joblib.dump(vectorizer, '../models/tfidf_vectorizer.pkl')
    joblib.dump(best_model, '../models/fake_review_model.pkl')
    
    with open('../models/metrics.json', 'w') as f:
        json.dump({'results': results, 'best_model': best_model_name}, f, indent=4)
        
    print("Training complete.")

if __name__ == "__main__":
    main()
