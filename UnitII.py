"""
Unit II: Vector Space Models, Capture Semantic Meaning, Continues Bag-of-Words, 
Relationships between, Relationships between Words, Capture Dependencies between Words, 
Visualize the Relationships in Two Dimensions Using PCA, Machine Translation and Document Search, 
Transform Word Vectors
"""

from collections import Counter
import re
from typing import Dict, List, Tuple

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CONCEPTS = {
    "Vector Space Models": "Represent text as vectors so distance/similarity can be computed.",
    "Capture Semantic Meaning": "Words/documents used in similar contexts have similar vectors.",
    "Continues Bag-of-Words": "Predict a center word from the average of surrounding context vectors.",
    "Relationships between": "Cosine similarity links related words and related documents.",
    "Relationships between Words": "Vector offsets support analogy-style relationships (a - b + c).",
    "Capture Dependencies between Words": "Windowed co-occurrence captures local dependencies between terms.",
    "Visualize the Relationships in Two Dimensions Using PCA": "PCA projects embeddings to 2D for inspection.",
    "Machine Translation and Document Search": "Nearest vectors support toy translation and TF-IDF supports search.",
    "Transform Word Vectors": "Linear transforms (rotation/scaling) preserve geometry while changing basis.",
}

DOCS = [
    "King and queen rule the kingdom with wisdom.",
    "Man and woman enjoy healthy food every day.",
    "Pizza and taco are popular food choices.",
    "Search systems find relevant documents quickly.",
    "Machine translation maps words across languages.",
    "Language models capture context and semantic meaning.",
]


def setup_nltk() -> None:
    resources = [("punkt", "tokenizers/punkt"), ("stopwords", "corpora/stopwords")]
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


def tokenize(text: str) -> List[str]:
    try:
        tokens = [t.lower() for t in word_tokenize(text)]
    except LookupError:
        tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return [t for t in tokens if t.isalpha() and t not in STOP_WORDS]


def preprocess_corpus(docs: List[str]) -> List[List[str]]:
    return [tokenize(doc) for doc in docs]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if np.allclose(a, 0) or np.allclose(b, 0):
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_cooccurrence(token_docs: List[List[str]], window: int = 2) -> Tuple[List[str], np.ndarray]:
    vocab = sorted({token for doc in token_docs for token in doc})
    index = {w: i for i, w in enumerate(vocab)}
    matrix = np.zeros((len(vocab), len(vocab)), dtype=float)

    for doc in token_docs:
        for i, center in enumerate(doc):
            left = max(0, i - window)
            right = min(len(doc), i + window + 1)
            for j in range(left, right):
                if i == j:
                    continue
                context = doc[j]
                matrix[index[center], index[context]] += 1.0
    return vocab, matrix


def to_ppmi(counts: np.ndarray) -> np.ndarray:
    total = counts.sum()
    if total == 0:
        return counts
    row_sum = counts.sum(axis=1, keepdims=True)
    col_sum = counts.sum(axis=0, keepdims=True)
    expected = (row_sum @ col_sum) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((counts * total + 1e-9) / (expected + 1e-9))
    pmi[np.isnan(pmi)] = 0.0
    pmi[pmi < 0] = 0.0
    return pmi


def build_word_vectors(token_docs: List[List[str]], window: int = 2, dim: int = 8) -> Dict[str, np.ndarray]:
    vocab, cooc = build_cooccurrence(token_docs, window=window)
    ppmi = to_ppmi(cooc)
    n_components = max(2, min(dim, len(vocab) - 1))
    reducer = TruncatedSVD(n_components=n_components, random_state=42)
    dense = reducer.fit_transform(ppmi)
    return {word: dense[i] for i, word in enumerate(vocab)}


def nearest_words(word: str, vectors: Dict[str, np.ndarray], top_k: int = 3) -> List[Tuple[str, float]]:
    if word not in vectors:
        return []
    scores = []
    for other, vec in vectors.items():
        if other == word:
            continue
        scores.append((other, cosine(vectors[word], vec)))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


def cbow_predict(context_words: List[str], vectors: Dict[str, np.ndarray]) -> Tuple[str, float]:
    valid = [w for w in context_words if w in vectors]
    if not valid:
        return "", 0.0
    context_vec = np.mean([vectors[w] for w in valid], axis=0)
    scored = [(w, cosine(context_vec, vec)) for w, vec in vectors.items() if w not in valid]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[0]


def analogy(a: str, b: str, c: str, vectors: Dict[str, np.ndarray], top_k: int = 3) -> List[Tuple[str, float]]:
    if any(word not in vectors for word in [a, b, c]):
        return []
    target = vectors[a] - vectors[b] + vectors[c]
    scored = []
    for word, vec in vectors.items():
        if word in {a, b, c}:
            continue
        scored.append((word, cosine(target, vec)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def dependency_pairs(token_docs: List[List[str]], window: int = 2, top_k: int = 8) -> List[Tuple[Tuple[str, str], int]]:
    counts = Counter()
    for doc in token_docs:
        for i, token in enumerate(doc):
            end = min(i + window + 1, len(doc))
            for j in range(i + 1, end):
                pair = tuple(sorted((token, doc[j])))
                counts[pair] += 1
    return counts.most_common(top_k)


def pca_projection(words: List[str], vectors: Dict[str, np.ndarray]) -> List[Tuple[str, float, float]]:
    selected = [w for w in words if w in vectors]
    mat = np.vstack([vectors[w] for w in selected])
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(mat)
    return [(w, float(x), float(y)) for w, (x, y) in zip(selected, coords)]


def document_search(docs: List[str], query: str) -> List[Tuple[int, float]]:
    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None)
    doc_matrix = vectorizer.fit_transform(docs)
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, doc_matrix).flatten()
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [(i, float(score)) for i, score in ranked]


def toy_translation(vectors: Dict[str, np.ndarray]) -> List[Tuple[str, str, float]]:
    lexicon = {"king": "rey", "queen": "reina", "food": "comida", "search": "buscar", "word": "palabra"}
    rng = np.random.default_rng(42)
    spanish_vectors = {
        es: vectors[en] + rng.normal(0.0, 0.01, size=vectors[en].shape)
        for en, es in lexicon.items()
        if en in vectors
    }
    results = []
    for en, es_true in lexicon.items():
        if en not in vectors or not spanish_vectors:
            continue
        sims = {es: cosine(vectors[en], vec) for es, vec in spanish_vectors.items()}
        best_es, best_score = max(sims.items(), key=lambda x: x[1])
        results.append((en, best_es, float(best_score)))
    return results


def transform_vectors(vectors: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    dim = len(next(iter(vectors.values())))
    theta = np.deg2rad(15)
    transform = np.eye(dim)
    transform[0, 0] = np.cos(theta)
    transform[0, 1] = -np.sin(theta)
    transform[1, 0] = np.sin(theta)
    transform[1, 1] = np.cos(theta)
    transform *= 1.1
    return {word: vec @ transform for word, vec in vectors.items()}


def print_header(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def main() -> None:
    print_header("CONCEPTUAL COVERAGE")
    for title, note in CONCEPTS.items():
        print(f"- {title}: {note}")

    token_docs = preprocess_corpus(DOCS)
    clean_docs = [" ".join(doc) for doc in token_docs]

    print_header("VECTOR SPACE MODELS")
    bow = CountVectorizer()
    bow_matrix = bow.fit_transform(clean_docs)
    print("Bag-of-words matrix shape:", bow_matrix.shape)
    print("Vocabulary sample:", bow.get_feature_names_out()[:10].tolist())

    vectors = build_word_vectors(token_docs, window=2, dim=8)

    print_header("CAPTURE SEMANTIC MEANING")
    for word in ["king", "queen", "food", "search"]:
        print(f"Nearest to {word}:", nearest_words(word, vectors, top_k=3))

    print_header("CONTINUES BAG-OF-WORDS")
    print("Context ['king', 'queen'] ->", cbow_predict(["king", "queen"], vectors))
    print("Context ['pizza', 'food'] ->", cbow_predict(["pizza", "food"], vectors))

    print_header("RELATIONSHIPS BETWEEN")
    doc_sim = cosine_similarity(bow_matrix)
    print("Doc1 vs Doc2 cosine:", round(float(doc_sim[0, 1]), 3))
    print("Doc3 vs Doc4 cosine:", round(float(doc_sim[2, 3]), 3))

    print_header("RELATIONSHIPS BETWEEN WORDS")
    print("king - man + woman ->", analogy("king", "man", "woman", vectors, top_k=3))

    print_header("CAPTURE DEPENDENCIES BETWEEN WORDS")
    for pair, count in dependency_pairs(token_docs, window=2, top_k=8):
        print(f"{pair}: {count}")

    print_header("PCA 2D RELATIONSHIPS")
    words_to_plot = ["king", "queen", "man", "woman", "food", "pizza", "search", "document"]
    for word, x, y in pca_projection(words_to_plot, vectors):
        print(f"{word:10s} -> ({x:+.3f}, {y:+.3f})")

    print_header("MACHINE TRANSLATION AND DOCUMENT SEARCH")
    for en, es, score in toy_translation(vectors):
        print(f"Translate '{en}' -> '{es}' (cos={score:.3f})")
    ranked_docs = document_search(DOCS, "language translation search")
    for rank, (doc_id, score) in enumerate(ranked_docs[:3], start=1):
        print(f"{rank}. score={score:.3f} -> {DOCS[doc_id]}")

    print_header("TRANSFORM WORD VECTORS")
    transformed = transform_vectors(vectors)
    print("Nearest to king (original):", nearest_words("king", vectors, top_k=3))
    print("Nearest to king (transformed):", nearest_words("king", transformed, top_k=3))


if __name__ == "__main__":
    main()
