"""
Unit VI: Building Models/ Case Studies : Question Answering: Transfer Learning with State-Of-The-Art 
Models, T5 and Bert, Model for Answering Questions, Chatbot: Examine Unique Challenges, 
Transformer Models Face and their Solutions, Chatbot using a Reformer Model
"""

import re
from typing import Dict, List, Sequence, Tuple

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import torch
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        ReformerConfig,
        ReformerModel,
        pipeline,
    )

    TRANSFORMERS_AVAILABLE = True
except Exception:
    torch = None
    AutoModelForQuestionAnswering = None
    AutoModelForSeq2SeqLM = None
    AutoTokenizer = None
    ReformerConfig = None
    ReformerModel = None
    pipeline = None
    TRANSFORMERS_AVAILABLE = False


CONCEPTS = {
    "Question Answering: Transfer Learning with State-Of-The-Art Models": "Use pretrained transformer checkpoints and fine-tune/adapt for QA.",
    "T5 and BERT": "BERT is strong for extractive QA; T5 solves tasks in text-to-text format.",
    "Model for Answering Questions": "A practical QA stack often uses retrieval + reader/generator.",
    "Transformer Models Face and their Solutions": "Quadratic attention and long-context limits are addressed with sparse/efficient attention.",
    "Reformer Model": "Reformer uses LSH attention and reversible layers to reduce memory/time cost.",
}

KNOWLEDGE_BASE = [
    "BERT is a bidirectional encoder transformer and is widely used for extractive question answering.",
    "T5 frames all NLP tasks as text-to-text and can generate answers from question plus context.",
    "Reformer reduces transformer memory usage using locality sensitive hashing attention and reversible layers.",
    "Transfer learning starts from pretrained checkpoints and adapts them to downstream tasks like QA.",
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


def retrieve_context(question: str, docs: Sequence[str], top_k: int = 2) -> List[Tuple[int, float, str]]:
    vectorizer = TfidfVectorizer(tokenizer=preprocess, token_pattern=None, ngram_range=(1, 2))
    doc_matrix = vectorizer.fit_transform(docs)
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, doc_matrix).flatten()
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    return [(idx, float(score), docs[idx]) for idx, score in ranked[:top_k]]


def demo_transfer_learning_qa(question: str, context: str) -> None:
    print("\n== Transfer Learning QA with BERT reader ==")
    if not TRANSFORMERS_AVAILABLE:
        print("transformers/torch not installed. Install: pip install torch transformers sentencepiece")
        return

    try:
        qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
        result = qa(question=question, context=context)
        print("Question:", question)
        print("Answer:", result.get("answer"), "| score=", round(float(result.get("score", 0.0)), 3))
    except Exception as exc:
        print("BERT QA pipeline could not run.")
        print("Reason:", exc)


def demo_t5_question_answering(question: str, context: str) -> None:
    print("\n== T5 text-to-text QA ==")
    if not TRANSFORMERS_AVAILABLE:
        print("transformers/torch not installed. Install: pip install torch transformers sentencepiece")
        return

    try:
        tokenizer = AutoTokenizer.from_pretrained("t5-small")
        model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
        prompt = f"question: {question} context: {context}"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
        output_ids = model.generate(**inputs, max_new_tokens=24)
        answer = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        print("Question:", question)
        print("Answer:", answer)
    except Exception as exc:
        print("T5 QA demo could not run.")
        print("Reason:", exc)


def demo_model_for_answering_questions() -> None:
    print("\n== Model for Answering Questions (retrieval + reader) ==")
    question = "How does Reformer reduce transformer cost?"
    retrieved = retrieve_context(question, KNOWLEDGE_BASE, top_k=2)
    print("Retrieved contexts:")
    for idx, score, text in retrieved:
        print(f"- doc{idx + 1} score={score:.3f}: {text}")

    best_context = retrieved[0][2]
    demo_transfer_learning_qa(question, best_context)
    demo_t5_question_answering(question, best_context)


def transformer_cost(n: int, d: int = 768) -> int:
    return n * n * d


def demo_transformer_challenges_and_solutions() -> None:
    print("\n== Transformer Challenges and Solutions ==")
    lengths = [64, 128, 256, 512]
    for n in lengths:
        print(f"Dense attention cost proxy for n={n}: {transformer_cost(n):,}")
    print("Challenges: quadratic attention, long context memory, decode latency.")
    print("Solutions: sparse attention (Reformer), KV caching, chunking, efficient kernels.")


def demo_reformer_model() -> None:
    print("\n== Reformer Model (actual model instantiation) ==")
    if not TRANSFORMERS_AVAILABLE:
        print("transformers/torch not installed. Install: pip install torch transformers")
        return

    try:
        torch.manual_seed(42)
        config = ReformerConfig(
            vocab_size=128,
            hidden_size=64,
            num_attention_heads=4,
            num_hidden_layers=2,
            axial_pos_shape=[16, 8],
            axial_pos_embds_dim=[32, 32],
            max_position_embeddings=128,
            lsh_attn_chunk_length=16,
            local_attn_chunk_length=16,
        )
        model = ReformerModel(config)
        input_ids = torch.tensor([[1, 5, 9, 7, 2, 11, 3, 4, 6, 8, 10, 12]])
        outputs = model(input_ids=input_ids)
        print("Input shape:", tuple(input_ids.shape))
        print("Output hidden-state shape:", tuple(outputs.last_hidden_state.shape))
        print("Reformer uses LSH attention + reversible layers for efficiency.")
    except Exception as exc:
        print("Reformer demo could not run.")
        print("Reason:", exc)


def print_header(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def main() -> None:
    print_header("CONCEPTUAL COVERAGE")
    for title, note in CONCEPTS.items():
        print(f"- {title}: {note}")

    print_header("END-TO-END CASE STUDY")
    demo_model_for_answering_questions()
    demo_transformer_challenges_and_solutions()
    demo_reformer_model()


if __name__ == "__main__":
    main()
