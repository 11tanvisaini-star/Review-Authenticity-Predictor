from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from src.preprocessing import clean_text

def calculate_similarity(text1, text2):
    """
    Calculates the cosine similarity between two texts using TF-IDF.
    """
    # Clean texts
    c_text1 = clean_text(text1)
    c_text2 = clean_text(text2)
    
    if not c_text1 or not c_text2:
        return 0.0
        
    vectorizer = TfidfVectorizer()
    try:
        tfidf_matrix = vectorizer.fit_transform([c_text1, c_text2])
        sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(sim)
    except ValueError:
        # Happens if vocabulary is empty
        return 0.0

def find_similar_in_corpus(query_text, corpus_df, top_n=3):
    """
    Finds the top_n most similar reviews in a given corpus dataframe.
    Assumes corpus_df has 'text_' column.
    """
    c_query = clean_text(query_text)
    if not c_query:
        return []
        
    # We will compute TF-IDF on the fly for the corpus + query for simplicity,
    # or use a pre-fitted vectorizer if passed. Doing it on the fly for a small subset.
    # To keep it fast, we only compare against a sample of the dataset (e.g., first 1000)
    sample_df = corpus_df.head(5000).copy()
    
    texts = [c_query] + sample_df['text_'].fillna('').tolist()
    
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    # query is at index 0
    cosine_similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    
    # Get top_n indices
    related_docs_indices = cosine_similarities.argsort()[:-top_n-1:-1]
    
    results = []
    for idx in related_docs_indices:
        sim_score = cosine_similarities[idx]
        if sim_score > 0.1:  # Threshold to ignore completely unrelated
            results.append({
                'text': sample_df.iloc[idx]['text_'],
                'similarity': sim_score,
                'label': sample_df.iloc[idx]['label']
            })
            
    return results
