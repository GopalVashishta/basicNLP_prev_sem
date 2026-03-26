"""
Unit III:  Autocorrect: Minimum Edit Distance, Spellchecker to Correct Misspelled Words, Part of Speech Tagging and Hidden Markov Models: About 
Markov Chains and Hidden Markov Models, Part-Of-Speech Tags using a Text Corpus, Autocomplete 
and Language Models: N-gram Language Models work by Calculating Sequence Probabilities, 
Autocomplete Language Model using a Text Corpus, Word Embeddings with Neural Networks: Word 
Embeddings, Semantic Meaning of Words
"""

from collections import Counter, defaultdict
import math
import re
from typing import Dict, List, Sequence, Tuple

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.lm import MLE
from nltk.lm.preprocessing import padded_everygram_pipeline
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tag.hmm import HiddenMarkovModelTrainer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier


CONCEPTS = {
    "Autocorrect: Minimum Edit Distance": "Use dynamic programming edit distance to fix spelling errors.",
    "Spellchecker to Correct Misspelled Words": "Rank candidate corrections by distance and corpus frequency.",
    "About Markov Chains": "A Markov chain models next-state probabilities from current state.",
    "Hidden Markov Models": "HMMs model hidden tags that emit observed words.",
    "Part-Of-Speech Tags using a Text Corpus": "Train an HMM POS tagger from tagged sentences.",
    "N-gram Language Models": "Estimate token probabilities using local context windows.",
    "N-gram Sequence Probabilities": "Compute sentence probability from chained conditional probabilities.",
    "Autocomplete Language Model using a Text Corpus": "Predict next token from an n-gram LM trained on corpus text.",
    "Word Embeddings with Neural Networks": "Train a small neural network and use hidden-layer weights as embeddings.",
    "Semantic Meaning of Words": "Words with related meaning have higher cosine similarity in embedding space.",
}

RAW_CORPUS = [
    "The king rules the kingdom",
    "The queen rules the kingdom",
    "The king and queen lead wisely",
    "Good food tastes fresh",
    "Healthy food gives energy",
    "Machine translation maps words across languages",
    "Autocomplete predicts the next word",
    "Language models estimate sequence probabilities",
]

TAGGED_CORPUS = [
    [("the", "DET"), ("king", "N"), ("rules", "V"), ("the", "DET"), ("kingdom", "N")],
    [("the", "DET"), ("queen", "N"), ("rules", "V"), ("wisely", "ADV")],
    [("good", "ADJ"), ("food", "N"), ("tastes", "V"), ("fresh", "ADJ")],
    [("language", "N"), ("models", "N"), ("predict", "V"), ("words", "N")],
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


def tokenize(text: str) -> List[str]:
    try:
        tokens = [t.lower() for t in word_tokenize(text)]
    except LookupError:
        tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return [t for t in tokens if t.isalpha()]


def normalize_tokens(tokens: Sequence[str]) -> List[str]:
    clean = [t for t in tokens if t not in STOP_WORDS]
    lemmas = [LEMMATIZER.lemmatize(t) for t in clean]
    return [STEMMER.stem(t) for t in lemmas]


def minimum_edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[m][n]


def build_vocab(corpus_tokens: List[List[str]]) -> Counter:
    return Counter(token for sent in corpus_tokens for token in sent)


def spellcheck(word: str, vocab: Counter, top_k: int = 3) -> List[Tuple[str, int, int]]:
    candidates = []
    for candidate, freq in vocab.items():
        dist = minimum_edit_distance(word, candidate)
        candidates.append((candidate, dist, freq))
    candidates.sort(key=lambda x: (x[1], -x[2], x[0]))
    return candidates[:top_k]


def build_markov_chain(corpus_tokens: List[List[str]]) -> Dict[str, Dict[str, float]]:
    transitions = defaultdict(Counter)
    for sent in corpus_tokens:
        chain = ["<s>"] + sent + ["</s>"]
        for i in range(len(chain) - 1):
            transitions[chain[i]][chain[i + 1]] += 1

    probs: Dict[str, Dict[str, float]] = {}
    for src, counts in transitions.items():
        total = sum(counts.values())
        probs[src] = {dst: c / total for dst, c in counts.items()}
    return probs


def train_hmm_pos_tagger(tagged_corpus: List[List[Tuple[str, str]]]):
    trainer = HiddenMarkovModelTrainer()
    return trainer.train_supervised(tagged_corpus)


def train_ngram_model(corpus_tokens: List[List[str]], n: int = 3) -> MLE:
    train_data, vocab = padded_everygram_pipeline(n, corpus_tokens)
    model = MLE(n)
    model.fit(train_data, vocab)
    return model


def sequence_probability(model: MLE, tokens: List[str], n: int = 3) -> float:
    padded = ["<s>"] * (n - 1) + tokens + ["</s>"]
    prob = 1.0
    for i in range(n - 1, len(padded)):
        context = tuple(padded[i - n + 1:i])
        prob *= model.score(padded[i], context)
    return prob


def autocomplete(model: MLE, prefix: List[str], vocab: List[str], n: int = 3) -> Tuple[str, float]:
    context = tuple((["<s>"] * (n - 1) + prefix)[-(n - 1):])
    scored = [(word, model.score(word, context)) for word in vocab if word != "<s>"]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[0]


def build_skipgram_pairs(corpus_tokens: List[List[str]], window_size: int = 2) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    vocab = sorted({token for sent in corpus_tokens for token in sent})
    index = {word: i for i, word in enumerate(vocab)}
    centers: List[int] = []
    contexts: List[int] = []

    for sent in corpus_tokens:
        for i, center in enumerate(sent):
            left = max(0, i - window_size)
            right = min(len(sent), i + window_size + 1)
            for j in range(left, right):
                if i == j:
                    continue
                centers.append(index[center])
                contexts.append(index[sent[j]])

    x = np.eye(len(vocab))[centers]
    y = np.array(contexts)
    return x, y, vocab


def train_word_embeddings(corpus_tokens: List[List[str]], emb_dim: int = 10) -> Tuple[Dict[str, np.ndarray], MLPClassifier]:
    x, y, vocab = build_skipgram_pairs(corpus_tokens, window_size=2)
    model = MLPClassifier(
        hidden_layer_sizes=(emb_dim,),
        activation="tanh",
        solver="lbfgs",
        random_state=42,
        max_iter=1000,
    )
    model.fit(x, y)
    embedding_matrix = model.coefs_[0]
    embeddings = {word: embedding_matrix[i] for i, word in enumerate(vocab)}
    return embeddings, model


def nearest_words(word: str, embeddings: Dict[str, np.ndarray], top_k: int = 3) -> List[Tuple[str, float]]:
    if word not in embeddings:
        return []
    words = list(embeddings.keys())
    matrix = np.vstack([embeddings[w] for w in words])
    query = embeddings[word].reshape(1, -1)
    sims = cosine_similarity(query, matrix)[0]
    pairs = [(w, float(sims[i])) for i, w in enumerate(words) if w != word]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


def print_header(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def main() -> None:
    print_header("CONCEPTUAL COVERAGE")
    for topic, note in CONCEPTS.items():
        print(f"- {topic}: {note}")

    token_corpus = [normalize_tokens(tokenize(text)) for text in RAW_CORPUS]
    token_corpus = [tokens for tokens in token_corpus if tokens]
    vocab_counter = build_vocab(token_corpus)

    print_header("AUTOCORRECT + SPELLCHECKER")
    wrong_words = ["qeen", "languae", "autocomplet", "fod"]
    for wrong in wrong_words:
        best = spellcheck(wrong, vocab_counter, top_k=1)[0]
        print(f"{wrong} -> {best[0]} (distance={best[1]}, freq={best[2]})")

    print_header("MARKOV CHAINS")
    markov = build_markov_chain(token_corpus)
    for src in ["king", "queen", "languag"]:
        print(f"Transitions from '{src}':", markov.get(src, {}))

    print_header("HMM POS TAGGING")
    hmm_model = train_hmm_pos_tagger(TAGGED_CORPUS)
    test_sentence = ["the", "queen", "rules", "fresh", "food"]
    print("Sentence:", test_sentence)
    print("Predicted tags:", hmm_model.tag(test_sentence))

    print_header("N-GRAM LANGUAGE MODEL + AUTOCOMPLETE")
    ngram_model = train_ngram_model(token_corpus, n=3)
    sent = ["languag", "model", "estim", "sequenc", "probabl"]
    prob = sequence_probability(ngram_model, sent, n=3)
    print(f"Sequence probability for {sent}: {prob:.8f}")
    vocab_words = sorted(vocab_counter.keys())
    prefix = ["king"]
    suggestion, score = autocomplete(ngram_model, prefix, vocab_words, n=3)
    print(f"Autocomplete for prefix {prefix}: {suggestion} (score={score:.6f})")

    print_header("WORD EMBEDDINGS WITH NEURAL NETWORKS")
    embeddings, _ = train_word_embeddings(token_corpus, emb_dim=10)
    for word in ["king", "queen", "food", "languag"]:
        print(f"Nearest to {word}:", nearest_words(word, embeddings, top_k=3))


if __name__ == "__main__":
    main()
