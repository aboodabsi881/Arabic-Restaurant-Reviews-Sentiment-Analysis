# Arabic Restaurant Reviews Sentiment Analysis

An end-to-end Natural Language Processing (NLP) project focused on classifying Arabic restaurant reviews into positive or negative sentiments. The pipeline covers customized text preprocessing designed for the Arabic script, feature extraction, and machine learning classification.

## 📌 Project Overview
Sentiment analysis for the Arabic language presents unique challenges due to its complex morphology, dialects, and orthographic variations. This project outlines a structured workflow using a Bag of Words representation alongside a Naive Bayes classifier to effectively predict customer sentiment from raw text reviews.

## 📊 Dataset Properties
The notebook processes a dataset named `Arabic_resturant_reviews.csv` consisting of:
* **Total Samples:** 800 rows
* **Columns:** * `review`: Raw Arabic text strings containing customer feedback.
    * `label`: Binary target integer where `1` indicates positive sentiment and `0` indicates negative sentiment.
* **Data Integrity:** 0 missing/null values detected across the dataset.

## 🛠️ NLP Preprocessing Workflow
To standardize and clean the Arabic textual data before feeding it into the model, the following sequence was implemented:

1.  **Regex-Based Character Filtering:** Non-Arabic characters, symbols, numbers, and punctuation are removed, leaving strictly Arabic text inputs (`[^أ-ي ؤ ء ئ ة ى]`).
2.  **Tokenization:** The text corpus is broken down into individualized words utilizing NLTK's `word_tokenize`.
3.  **Arabic Stopwords Removal:** Common Arabic words that provide little semantic context (e.g., prepositions, conjunctions) are excluded using NLTK's built-in Arabic stopwords corpus.
4.  **Stemming:** Words are reduced to their core roots using the `ISRIStemmer` (Information Retrieval Arabic Stemmer) which is specifically optimized for handling Arabic morphological structures.

## 🤖 Modeling & Training
* **Feature Extraction:** Cleaned text data is mapped to numerical features using a `CountVectorizer` (Bag of Words approach) capping at a maximum feature size of 9,000.
* **Train-Test Split:** The dataset is split into training and testing subsets (20% allocated for testing, 800 total samples yields a test size of 160).
* **Classification Algorithm:** A Gaussian Naive Bayes (`GaussianNB`) model was trained on the vector arrays.

## 📈 Model Performance
The classifier demonstrated remarkable accuracy on the unseen test set evaluation:
* **Overall Classification Accuracy:** **98.125%**
* **Confusion Matrix:**
    ```python
    [[78  0]
     [ 3 79]]
    ```
    * **True Negatives (Negative reviews correctly classified):** 78
    * **False Positives (Negative reviews misclassified as positive):** 0
    * **False Negatives (Positive reviews misclassified as negative):** 3
    * **True Positives (Positive reviews correctly classified):** 79

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed along with the necessary library suite:
```bash
pip install numpy pandas scikit-learn nltk
