# Email Spam Detection (NLP)

An NLP-based project that classifies emails as **spam** or **ham** (not spam). Text is cleaned and processed with spaCy and NLTK, converted into features with CountVectorizer, and classified with machine learning models. The trained model is served through a FastAPI backend.

## Dataset
- Source: [Spam Emails dataset on Kaggle](https://www.kaggle.com/datasets/abdallahwagih/spam-emails) (`spam.csv`)
- Columns: `Category` (ham/spam label) and `Message` (text)
- Size: 5,572 messages (5,157 unique), about 87% ham and 13% spam
- Test set: 1,115 samples (149 spam, 966 ham)

## Approach
1. Text preprocessing (NLP): lowercasing, tokenization, stop-word removal, lemmatization using spaCy and NLTK
2. Feature extraction: Bag-of-words features with CountVectorizer
3. Class balancing: The sampling technique you used, oversampling / undersampling
4. Models: Multinomial Naive Bayes and Random Forest, built with scikit-learn
5. Evaluation and optimization: hyperparameter tuning, cross-validation
6. Model saving: Trained model and vectorizer are saved and loaded with joblib
8. Backend API: FastAPI app served with Uvicorn, with request and response validation for the prediction endpoint

## Results
Evaluated on a held-out test set of 1,115 emails (149 spam, 966 ham).

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 | Macro F1 |
|-------|----------|----------------|-------------|---------|----------|
| Multinomial Naive Bayes | 0.98 | 0.94 | 0.89 | 0.92 | 0.95 |

Confusion matrix:
|  | Predicted spam | Predicted ham |
|--|----------------|---------------|
| Actual spam | 133 | 16 |
| Actual ham | 8 | 958 |



## How to Run

1. Clone the repository:
```bash
git clone https://github.com/Kalzdfw34/email_spam_detection.git
cd email_spam_detection
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download the spaCy model and NLTK data:
```bash
python -m spacy download en_core_web_sm
```

5. Run the API:
```bash
uvicorn src.api.app:app --reload
```

6. Open http://127.0.0.1:8000/docs in your browser to test the API.

## Tech Stack
- NLP: spaCy, NLTK, CountVectorizer
- Machine learning: scikit-learn (Naive Bayes, Random Forest), joblib
- Backend: FastAPI, Uvicorn, request/response validation
- Language: Python
