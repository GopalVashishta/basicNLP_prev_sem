"""
Unit V: NLP with Sequence and Attention Models NLP with Sequence and Attention Models: Introduction to Sequence 
Models, Recurrent Neural Networks and their limitations, Long Short-Term Memory (LSTM), 
Applications, POS Tagging, Named Entity Recognition, Neural Machine Translation, Shortcomings of a 
Traditional seq2seq Model, Introduction to Attention Mechanism
"""

import re
from typing import Dict, List, Sequence, Tuple

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    TORCH_AVAILABLE = False


CONCEPTS = {
    "Sequence Models": "Model ordered token sequences where earlier tokens influence later predictions.",
    "Recurrent Neural Networks and their limitations": "RNNs process one step at a time but can forget long-range context.",
    "Long Short-Term Memory (LSTM)": "LSTM introduces gated memory to retain useful context for longer spans.",
    "Applications": "Sequence models power POS tagging, NER, and neural machine translation.",
    "POS Tagging": "Assign grammatical tags to each token using contextual sequence signals.",
    "Named Entity Recognition": "Label tokens as named entities such as person, location, or organization.",
    "Neural Machine Translation": "Map source sequence representations to target-language tokens.",
    "Shortcomings of a Traditional seq2seq Model": "A single fixed context vector is a bottleneck on long inputs.",
    "Attention Mechanism": "Attention computes token-level alignment weights for context-aware decoding.",
}

RAW_TEXTS = [
    "The king rules the old kingdom.",
    "The queen leads the royal court.",
    "Alice visits London for research.",
    "OpenAI builds language models.",
    "Machine translation maps source words to target words.",
]

NEXT_TOKEN_DATA = [
    (["the", "king"], "rules"),
    (["the", "queen"], "rules"),
    (["good", "food"], "tastes"),
    (["machine", "translation"], "maps"),
    (["language", "model"], "predicts"),
    (["named", "entity"], "recognition"),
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


def preprocess(text: str) -> List[str]:
    try:
        tokens = [t.lower() for t in word_tokenize(text)]
    except LookupError:
        tokens = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    tokens = [t for t in tokens if t.isalpha() and t not in STOP_WORDS]
    lemmas = [LEMMATIZER.lemmatize(t) for t in tokens]
    return [STEMMER.stem(t) for t in lemmas]


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()


def build_vocab(token_sequences: Sequence[Sequence[str]]) -> Dict[str, int]:
    words = sorted({w for seq in token_sequences for w in seq})
    return {w: i for i, w in enumerate(words)}


def encode_sequence(tokens: Sequence[str], vocab_index: Dict[str, int]) -> List[int]:
    return [vocab_index[token] for token in tokens]


def run_real_decay_demo(cell_type: str) -> List[Tuple[int, float]]:
    if not TORCH_AVAILABLE:
        return []

    torch.manual_seed(42)
    input_size, hidden_size = 4, 4

    if cell_type == "RNN":
        cell = nn.RNNCell(input_size, hidden_size)
    elif cell_type == "LSTM":
        cell = nn.LSTMCell(input_size, hidden_size)
    else:
        cell = nn.GRUCell(input_size, hidden_size)

    x_a0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    x_b0 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    filler = torch.zeros(input_size)

    if cell_type == "LSTM":
        h_a, c_a = cell(x_a0, (torch.zeros(hidden_size), torch.zeros(hidden_size)))
        h_b, c_b = cell(x_b0, (torch.zeros(hidden_size), torch.zeros(hidden_size)))
    else:
        h_a = cell(x_a0, torch.zeros(hidden_size))
        h_b = cell(x_b0, torch.zeros(hidden_size))

    checks = []
    for t in range(1, 26):
        if cell_type == "LSTM":
            h_a, c_a = cell(filler, (h_a, c_a))
            h_b, c_b = cell(filler, (h_b, c_b))
            dist = float(torch.norm(c_a - c_b).item())
        else:
            h_a = cell(filler, h_a)
            h_b = cell(filler, h_b)
            dist = float(torch.norm(h_a - h_b).item())
        if t in {1, 5, 10, 20, 25}:
            checks.append((t, dist))
    return checks


def train_next_token_model(cell_type: str, epochs: int = 220):
    if not TORCH_AVAILABLE:
        return None, None, None

    torch.manual_seed(7)
    all_tokens = [prefix + [target] for prefix, target in NEXT_TOKEN_DATA]
    vocab_index = build_vocab(all_tokens)
    inv_vocab = {i: w for w, i in vocab_index.items()}

    x = torch.tensor([encode_sequence(prefix, vocab_index) for prefix, _ in NEXT_TOKEN_DATA], dtype=torch.long)
    y = torch.tensor([vocab_index[target] for _, target in NEXT_TOKEN_DATA], dtype=torch.long)

    class NextTokenNet(nn.Module):
        def __init__(self, vocab_size: int, recurrent_type: str):
            super().__init__()
            embed_dim, hidden = 16, 20
            self.embedding = nn.Embedding(vocab_size, embed_dim)
            if recurrent_type == "RNN":
                self.recurrent = nn.RNN(embed_dim, hidden, batch_first=True)
            elif recurrent_type == "LSTM":
                self.recurrent = nn.LSTM(embed_dim, hidden, batch_first=True)
            else:
                self.recurrent = nn.GRU(embed_dim, hidden, batch_first=True)
            self.fc = nn.Linear(hidden, vocab_size)

        def forward(self, tokens):
            emb = self.embedding(tokens)
            out, _ = self.recurrent(emb)
            last = out[:, -1, :]
            return self.fc(last)

    model = NextTokenNet(len(vocab_index), cell_type)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        logits = model(x)
        pred = torch.argmax(logits, dim=1)
        acc = float((pred == y).float().mean().item())

    return model, vocab_index, inv_vocab, acc


def predict_next(model, vocab_index: Dict[str, int], inv_vocab: Dict[int, str], prefix: List[str]) -> str:
    if not TORCH_AVAILABLE:
        return ""
    x = torch.tensor([encode_sequence(prefix, vocab_index)], dtype=torch.long)
    with torch.no_grad():
        logits = model(x)
        idx = int(torch.argmax(logits, dim=1).item())
    return inv_vocab[idx]


def pos_tagging_demo(sentence: str) -> List[Tuple[str, str]]:
    tokens = [t.lower() for t in preprocess(sentence)]
    try:
        return nltk.pos_tag(tokens)
    except LookupError:
        return [(t, "NN") for t in tokens]


def ner_demo(sentence: str) -> List[Tuple[str, str]]:
    person = {"alice", "bob"}
    location = {"london", "paris", "delhi"}
    organization = {"openai", "acme"}
    tokens = [t.lower() for t in re.findall(r"\b[a-zA-Z]+\b", sentence)]

    labels = []
    for token in tokens:
        if token in person:
            labels.append((token, "B-PER"))
        elif token in location:
            labels.append((token, "B-LOC"))
        elif token in organization:
            labels.append((token, "B-ORG"))
        else:
            labels.append((token, "O"))
    return labels


SRC_EMBED = {
    "hello": np.array([0.90, 0.10, 0.00]),
    "my": np.array([0.25, 0.10, 0.70]),
    "friend": np.array([0.10, 0.85, 0.10]),
}

TGT_EMBED = {
    "hola": np.array([0.88, 0.12, 0.00]),
    "mi": np.array([0.26, 0.10, 0.68]),
    "amigo": np.array([0.12, 0.83, 0.10]),
}


def nearest_target(vector: np.ndarray) -> Tuple[str, float]:
    words = list(TGT_EMBED.keys())
    mat = np.vstack([TGT_EMBED[w] for w in words])
    sims = cosine_similarity(vector.reshape(1, -1), mat).ravel()
    idx = int(np.argmax(sims))
    return words[idx], float(sims[idx])


def traditional_seq2seq_context(source_tokens: List[str]) -> np.ndarray:
    states = [SRC_EMBED[t] for t in source_tokens if t in SRC_EMBED]
    if not states:
        return np.zeros(3)
    return np.mean(states, axis=0)


def attention_context(source_tokens: List[str], query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    states = [SRC_EMBED[t] for t in source_tokens if t in SRC_EMBED]
    if not states:
        return np.zeros(3), np.array([])
    enc = np.vstack(states)
    scores = enc @ query
    weights = softmax(scores)
    context = np.sum(enc * weights[:, None], axis=0)
    return context, weights


def print_header(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def main() -> None:
    print_header("CONCEPTUAL COVERAGE")
    for topic, note in CONCEPTS.items():
        print(f"- {topic}: {note}")

    print_header("ACTUAL RNN / LSTM / GRU")
    if not TORCH_AVAILABLE:
        print("PyTorch is not installed. Install with: pip install torch")
        print("RNN/LSTM/GRU demos are enabled automatically once torch is available.")
    else:
        for cell in ["RNN", "LSTM", "GRU"]:
            checks = run_real_decay_demo(cell)
            print(f"{cell} long-range retention checkpoints:", checks)

        for cell in ["RNN", "LSTM", "GRU"]:
            model, vocab_index, inv_vocab, acc = train_next_token_model(cell)
            pred1 = predict_next(model, vocab_index, inv_vocab, ["the", "queen"])
            pred2 = predict_next(model, vocab_index, inv_vocab, ["machine", "translation"])
            print(f"{cell} next-token train-acc={acc:.2f}, preds=([the queen]->{pred1}, [machine translation]->{pred2})")

    print_header("APPLICATION: POS TAGGING")
    print(pos_tagging_demo("The fast model predicts words quickly"))

    print_header("APPLICATION: NAMED ENTITY RECOGNITION")
    print(ner_demo("Alice from OpenAI visited London with Bob"))

    source = ["hello", "my", "friend"]
    print_header("APPLICATION: NEURAL MACHINE TRANSLATION")
    base_context = traditional_seq2seq_context(source)
    base_word, base_score = nearest_target(base_context)
    print("Source tokens:", source)
    print("Traditional seq2seq decoded token:", (base_word, round(base_score, 3)))

    print_header("SHORTCOMING OF TRADITIONAL SEQ2SEQ")
    print("Single fixed context used for all decode steps:", np.round(base_context, 3).tolist())
    print("This bottleneck loses token-level alignment on longer sequences.")

    print_header("ATTENTION MECHANISM")
    query_1 = np.array([0.95, 0.05, 0.00])
    query_2 = np.array([0.10, 0.85, 0.05])
    ctx1, w1 = attention_context(source, query_1)
    ctx2, w2 = attention_context(source, query_2)
    pred1 = nearest_target(ctx1)
    pred2 = nearest_target(ctx2)
    print("Attention weights step-1:", np.round(w1, 3).tolist(), "->", (pred1[0], round(pred1[1], 3)))
    print("Attention weights step-2:", np.round(w2, 3).tolist(), "->", (pred2[0], round(pred2[1], 3)))


if __name__ == "__main__":
    main()
