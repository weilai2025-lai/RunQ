"""Pinned LongBench English F1 functions and the RunQ QuALITY v2 parser."""
import re, string
from collections import Counter

# longbench.metrics.py sha256 e22e2a2662e0f7e683137fa3541f64edb6a801e9138d16d2f3459a6ab9941323

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def qa_f1_score(prediction, ground_truth, **kwargs):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    return f1_score(prediction_tokens, ground_truth_tokens)

# score_v2.py sha256 ef3cda07533641dbfb16ff4b4644a80bf2c86ad53b25649caf1a5e9430f8d843

def normalized(text):
    return ' '.join(text.strip().rstrip('.').split()).casefold()

def parse_quality(answer, options):
    text = re.sub(r'^\s*answer\s*:\s*', '', answer, flags=re.I).strip()
    bare = re.fullmatch(r'([1-4])[.)]?', text)
    if bare:
        return int(bare.group(1))
    labeled = re.fullmatch(r'([1-4])[.)]\s+(.+)', text, flags=re.S)
    if labeled:
        label = int(labeled.group(1))
        return label if normalized(labeled.group(2)) == normalized(options[label - 1]) else None
    matches = [i + 1 for i, option in enumerate(options) if normalized(text) == normalized(option)]
    return matches[0] if len(matches) == 1 else None
