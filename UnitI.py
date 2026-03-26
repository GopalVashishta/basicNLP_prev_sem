"""
Unit I:  Linguistic essentials, Morphology, Syntax, Semantics, Basic Text Processing, Tokenization, Lemmatization, Stemming, Stop 
words, Capturing word dependency using TF-IDF
"""

from collections import Counter
from typing import Dict, List, Set, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CONCEPTS = {
    "NLP introduction": "NLP helps computers process and understand human language.",
    "Origin of NLP": "NLP evolved from rule-based systems to statistical and modern ML methods.",
    "Language and Knowledge": "Text understanding improves when linguistic signals and knowledge are combined.",
    "The challenges of NLP": "Ambiguity, context dependence, multilinguality, and noisy text are major challenges.",
    "Language and Grammar": "Grammar connects morphology, syntax, and semantics for valid language understanding.",
    "NLP applications": "Search, chatbots, sentiment analysis, translation, summarization, and extraction.",
    "Linguistic essentials": "Morphology + syntax + semantics form the core of NLP analysis.",
    "Morphology": "Studies word forms, stems, and inflections.",
    "Syntax": "Studies sentence structure and dependency relations.",
    "Semantics": "Studies meaning of words and sentences.",
    "Basic Text Processing": "Tokenize -> remove stop words -> lemmatize/stem -> vectorize.",
    "Tokenization": "Split text into processable tokens.",
    "Lemmatization": "Convert words to normalized dictionary forms.",
    "Stemming": "Strip suffixes to approximate root forms.",
    "Stop words": "Common words removed to reduce noise.",
    "Capturing word dependency using TF-IDF": "Use TF-IDF salience + local co-occurrence windows to rank word pairs.",
}

def setup_nltk() -> None:
    required_resources = ["punkt", "stopwords", "wordnet", "omw-1.4"]
    for resource in required_resources:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            try:
                nltk.data.find(f"tokenizers/{resource}")
            except LookupError:
                nltk.download(resource, quiet=True)


setup_nltk()

STOP_WORDS: Set[str] = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
STEMMER = PorterStemmer()


def tokenize(text: str) -> List[str]:
    return [tok.lower() for tok in word_tokenize(text) if tok.isalpha()]


def lemmatize(token: str) -> str:
    return LEMMATIZER.lemmatize(token)


def stem(token: str) -> str:
    return STEMMER.stem(token)


def preprocess_tokens(text: str) -> Dict[str, List[str]]:
    tokens = tokenize(text)
    filtered = [t for t in tokens if t not in STOP_WORDS]
    lemmas = [lemmatize(t) for t in filtered]
    stems = [stem(t) for t in filtered]
    return {"tokens": tokens, "filtered": filtered, "lemmas": lemmas, "stems": stems}


def vectorizer_preprocessor(text: str) -> str:
    return " ".join(preprocess_tokens(text)["lemmas"])


def top_terms_for_doc(matrix, feature_names: List[str], doc_idx: int, top_k: int = 5) -> List[Tuple[str, float]]:
    row = matrix.getrow(doc_idx)
    pairs = [(feature_names[i], float(v)) for i, v in zip(row.indices, row.data)]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs[:top_k]


def build_dependency_pairs(
    doc_text: str,
    term_weights: Dict[str, float],
    window_size: int = 2,
    top_k_terms: int = 5,
    max_pairs: int = 6,
) -> List[Tuple[Tuple[str, str], float]]:
    lemmas = preprocess_tokens(doc_text)["lemmas"]
    salient = {
        term
        for term, _ in sorted(
            [(t, w) for t, w in term_weights.items() if " " not in t],
            key=lambda x: x[1],
            reverse=True,
        )[:top_k_terms]
    }

    pair_counts = Counter()
    for i, term in enumerate(lemmas):
        end = min(i + window_size + 1, len(lemmas))
        for j in range(i + 1, end):
            neighbor = lemmas[j]
            if term == neighbor:
                continue
            pair = tuple(sorted((term, neighbor)))
            pair_counts[pair] += 1

    scored = []
    for pair, freq in pair_counts.items():
        if pair[0] in salient or pair[1] in salient:
            score = freq * (term_weights.get(pair[0], 0.0) + term_weights.get(pair[1], 0.0))
            scored.append((pair, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:max_pairs]


def print_header(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def main() -> None:
    docs = [
        "Natural Language Processing enables computers to understand human language.",
        "Tokenization splits text while lemmatization and stemming normalize words.",
        "TF-IDF highlights terms that are frequent in one document but rare across documents.",
        "Syntax and semantics improve contextual understanding in NLP applications.",
    ]

    print_header("UNIT I CONCEPTUAL COVERAGE")
    for k, v in CONCEPTS.items():
        print(f"- {k}: {v}")

    print_header("BASIC TEXT PROCESSING")
    processed_docs = []
    for i, doc in enumerate(docs, start=1):
        p = preprocess_tokens(doc)
        processed_docs.append(p)
        print(f"\nDoc {i}: {doc}")
        print("Tokens:", p["tokens"])
        print("Without stop words:", p["filtered"])
        print("Lemmas:", p["lemmas"])
        print("Stems:", p["stems"])

    vectorizer = TfidfVectorizer(
        preprocessor=vectorizer_preprocessor,
        tokenizer=str.split,
        token_pattern=None,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(docs)
    feature_names = vectorizer.get_feature_names_out().tolist()

    print_header("TF-IDF SALIENCE")
    doc_term_maps: List[Dict[str, float]] = []
    for i in range(len(docs)):
        top_terms = top_terms_for_doc(tfidf_matrix, feature_names, i, top_k=4)
        row = tfidf_matrix.getrow(i)
        doc_term_map = {feature_names[idx]: float(val) for idx, val in zip(row.indices, row.data)}
        doc_term_maps.append(doc_term_map)
        print(f"Doc {i + 1} top terms -> " + ", ".join(f"{t}:{w:.3f}" for t, w in top_terms))

    print_header("DOCUMENT SIMILARITY")
    similarity = cosine_similarity(tfidf_matrix)
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            print(f"Doc {i + 1} vs Doc {j + 1}: {similarity[i][j]:.3f}")

    print_header("TF-IDF QUERY SEARCH")
    query = "language processing applications"
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    for rank, (doc_idx, score) in enumerate(ranked[:3], start=1):
        print(f"{rank}. score={score:.3f} -> {docs[doc_idx]}")

    print_header("WORD DEPENDENCY CUES (TF-IDF + CO-OCCURRENCE)")
    for i, doc in enumerate(docs):
        pairs = build_dependency_pairs(doc, doc_term_maps[i], window_size=2, top_k_terms=5, max_pairs=6)
        if not pairs:
            print(f"Doc {i + 1}: no salient pairs")
            continue
        print(
            f"Doc {i + 1} pairs -> "
            + ", ".join(f"({a},{b}):{score:.3f}" for (a, b), score in pairs)
        )


if __name__ == "__main__":
    main()
