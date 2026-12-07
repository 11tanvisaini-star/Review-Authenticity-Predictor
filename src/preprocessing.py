import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

def _ensure_nltk_resource(resource_path, package_name):
    for candidate in (resource_path, f"{resource_path}.zip"):
        try:
            nltk.data.find(candidate)
            return
        except LookupError:
            continue
    nltk.download(package_name, quiet=True)

_ensure_nltk_resource('corpora/stopwords', 'stopwords')
_ensure_nltk_resource('tokenizers/punkt', 'punkt')
_ensure_nltk_resource('tokenizers/punkt_tab', 'punkt_tab')

_STOP_WORDS = set(stopwords.words('english'))

def clean_text(text):
    """
    Cleans the input text by:
    - Lowercasing
    - Removing punctuation
    - Removing numbers
    - Tokenizing
    - Removing stopwords
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercase
    text = text.lower()
    
    # 2. Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # 3. Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # 4. Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # 5. Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # 6. Tokenize & remove stopwords
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in _STOP_WORDS]
    
    return ' '.join(tokens)
