"""
Unit IV: Sentiment Analysis with Logistic Regression, Extract Features from Text into Numerical Vectors, Binary Classifier using a Logistic 
Regression, Sentiment Analysis with Naïve Bayes, Bayes' rule for Conditional Probabilities, Naive 
Bayes Classifier
"""

import re
from typing import Dict, List, Sequence, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB


CONCEPTS = {
    "Sentiment Analysis with Logistic Regression": "Train a discriminative model that predicts sentiment probability.",
    "Extract Features from Text into Numerical Vectors": "Convert text into count and TF-IDF vectors for ML models.",
    "Binary Classifier using a Logistic Regression": "Use probability thresholding (p >= 0.5) for binary labels.",
    "Sentiment Analysis with Naïve Bayes": "Model class-conditional word likelihoods and choose max posterior.",
    "Bayes' rule for Conditional Probabilities": "P(C|X) = P(X|C)P(C) / P(X), used by Naive Bayes classifiers.",
    "Naive Bayes Classifier": "MultinomialNB applies Bayes rule with independence assumptions on token features.",
}

TRAIN_DATA = [
    ("I love this movie and the acting is amazing", 1),
    ("What a fantastic and wonderful film", 1),
    ("Great story and brilliant direction", 1),
    ("I hate this movie and the plot is awful", 0),
    ("Terrible acting and boring screenplay", 0),
    ("Worst film experience ever", 0),
]

TEST_DATA = [
    ("amazing direction and great acting", 1),
    ("boring plot and terrible movie", 0),
    ("fantastic story", 1),
    ("worst acting", 0),
]


def setup_nltk() -> None:
    resources = [
        ("punkt", "tokenizers/punkt"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]
    for name, path in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


setup_nltk()
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    STOP_WORDS = set(ENGLISH_STOP_WORDS)

LEMMATIZER = WordNetLemmatizer()
STEMMER = PorterStemmer()


def normalize(text: str) -> List[str]:
    try:
        tokens = [t.lower() for t in word_tokenize(text)]
    except LookupError:
        tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    tokens = [t for t in tokens if t.isalpha() and t not in STOP_WORDS]
    lemmas = [LEMMATIZER.lemmatize(t) for t in tokens]
    return [STEMMER.stem(t) for t in lemmas]


def split_xy(data: Sequence[Tuple[str, int]]) -> Tuple[List[str], List[int]]:
    texts = [x for x, _ in data]
    labels = [y for _, y in data]
    return texts, labels


def extract_features(train_texts: List[str], test_texts: List[str]):
    count_vectorizer = CountVectorizer(analyzer=normalize)
    tfidf_vectorizer = TfidfVectorizer(analyzer=normalize, ngram_range=(1, 2))

    x_train_count = count_vectorizer.fit_transform(train_texts)
    x_test_count = count_vectorizer.transform(test_texts)
    x_train_tfidf = tfidf_vectorizer.fit_transform(train_texts)
    x_test_tfidf = tfidf_vectorizer.transform(test_texts)

    return (
        count_vectorizer,
        tfidf_vectorizer,
        x_train_count,
        x_test_count,
        x_train_tfidf,
        x_test_tfidf,
    )


def train_logistic_regression(x_train, y_train) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(x_train, y_train)
    return model


def train_naive_bayes(x_train, y_train) -> MultinomialNB:
    model = MultinomialNB(alpha=1.0)
    model.fit(x_train, y_train)
    return model


def bayes_rule_example() -> float:
    p_positive = 0.5
    p_word_given_positive = 0.7
    p_word_given_negative = 0.2
    p_negative = 1 - p_positive
    p_word = p_word_given_positive * p_positive + p_word_given_negative * p_negative
    return (p_word_given_positive * p_positive) / p_word


def print_header(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def main() -> None:
    print_header("CONCEPTUAL COVERAGE")
    for topic, note in CONCEPTS.items():
        print(f"- {topic}: {note}")

    train_texts, y_train = split_xy(TRAIN_DATA)
    test_texts, y_test = split_xy(TEST_DATA)

    (
        count_vectorizer,
        tfidf_vectorizer,
        x_train_count,
        x_test_count,
        x_train_tfidf,
        x_test_tfidf,
    ) = extract_features(train_texts, test_texts)

    print_header("EXTRACT FEATURES INTO NUMERICAL VECTORS")
    print("Count matrix shape:", x_train_count.shape)
    print("TF-IDF matrix shape:", x_train_tfidf.shape)
    print("Count vocab sample:", count_vectorizer.get_feature_names_out()[:10].tolist())
    print("TF-IDF vocab sample:", tfidf_vectorizer.get_feature_names_out()[:10].tolist())

    logistic_model = train_logistic_regression(x_train_tfidf, y_train)
    lr_probs = logistic_model.predict_proba(x_test_tfidf)[:, 1]
    lr_preds = [1 if p >= 0.5 else 0 for p in lr_probs]

    print_header("SENTIMENT ANALYSIS WITH LOGISTIC REGRESSION")
    for text, prob, pred in zip(test_texts, lr_probs, lr_preds):
        print(f"{text} -> prob_pos={prob:.3f}, pred={pred}")
    print("Logistic accuracy:", round(accuracy_score(y_test, lr_preds), 3))

    print_header("BINARY CLASSIFIER USING LOGISTIC REGRESSION")
    print("Rule: predict 1 if probability >= 0.5, else 0")

    nb_model = train_naive_bayes(x_train_count, y_train)
    nb_preds = nb_model.predict(x_test_count)

    print_header("SENTIMENT ANALYSIS WITH NAIVE BAYES")
    for text, pred in zip(test_texts, nb_preds):
        print(f"{text} -> pred={int(pred)}")
    print("Naive Bayes accuracy:", round(accuracy_score(y_test, nb_preds), 3))

    print_header("BAYES' RULE FOR CONDITIONAL PROBABILITIES")
    print("Example P(positive|word='great') =", round(bayes_rule_example(), 3))

    print_header("NAIVE BAYES CLASSIFIER")
    print("Class log priors:", nb_model.class_log_prior_)
    print("Feature log prob matrix shape:", nb_model.feature_log_prob_.shape)


if __name__ == "__main__":
    main()
