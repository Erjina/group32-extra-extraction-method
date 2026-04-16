from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
except Exception:
    SentenceTransformer = None
    KMeans = None

ELEMENTS = ["participants", "interventions", "outcomes"]

def load_json(path: str | Path) -> List[Dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()

def dedupe_keep_order(items: Sequence[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        item = normalize_ws(item)
        if item and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out

def split_sentences(text: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in raw if len(s.strip()) > 3]

POPULATION_PATTERNS = [
    r"((?:patients|subjects|participants|adults|children|women|men)\s+with\s+[^.;]+)",
    r"((?:elderly|postoperative|recurrent|pediatric|adult)\s+[^.;]{0,80}(?:patients|subjects|participants))",
    r"(\d+\s+(?:eligible\s+)?(?:patients|subjects|participants)[^.;]*)",
    r"((?:adults|children)\s+with\s+[^.;]+)",
]

INTERVENTION_PATTERNS = [
    r"randomized to receive either\s+(.+?)\s+or\s+",
    r"treated with\s+([^.;]+)",
    r"received\s+([^.;]+)",
    r"study of\s+(.+?)\s+(?:versus|vs\.?|compared with)",
    r"application of\s+([^.;]+)",
]

OUTCOME_KEYWORDS = [
    "survival", "overall survival", "progression-free survival", "response",
    "response rates", "pain", "pain sensitivity", "remission", "toxicity",
    "adverse events", "adverse effects", "diarrhea", "safety", "efficacy",
    "visual search performance", "visual discrimination ability",
    "unique item detection", "pressure pain threshold", "ppt", "vas",
]

POP_HINTS = [
    "patients with", "subjects with", "participants with", "adults with", "children with",
    "women with", "men with", "eligible patients", "measurable", "disease", "carcinoma",
    "pain", "autism",
]
INT_HINTS = [
    "treated with", "received", "versus", "vs", "group", "arm", "therapy", "cream",
    "phonophoresis", "placebo-controlled", "pld", "topotecan", "capecitabine",
    "radiotherapy", "visual search",
]
OUT_HINTS = [
    "survival", "response", "toxicity", "pain", "adverse", "efficacy", "safety",
    "improved", "decreased", "increased", "significant", "threshold",
    "performance", "detection", "diarrhea",
]

def first_match(patterns: Sequence[str], text: str, flags: int = re.I) -> str:
    for pat in patterns:
        m = re.search(pat, text, flags=flags)
        if m:
            return normalize_ws(m.group(1) if m.groups() else m.group(0))
    return ""

def classify_sentence_rule(sentence: str) -> Optional[str]:
    low = sentence.lower()
    if any(h in low for h in OUT_HINTS) and any(
        k in low for k in [
            "survival", "response", "toxicity", "adverse", "efficacy", "safety",
            "significant", "decreased", "increased", "performance", "detection",
            "threshold", "diarrhea",
        ]
    ):
        return "outcomes"
    if any(h in low for h in INT_HINTS):
        return "interventions"
    if any(h in low for h in POP_HINTS):
        return "participants"
    return None

def extract_outcomes_from_text(text: str) -> List[str]:
    hits: List[str] = []
    low = text.lower()
    for kw in OUTCOME_KEYWORDS:
        if kw.lower() in low:
            hits.append(kw)
    phrase_hits = re.findall(
        r"((?:longer|shorter|reduced|improved|higher|lower|severe|significant(?:ly)?|increased|decreased)"
        r"[^.;]{0,60}(?:survival|response|pain|toxicity|adverse events|diarrhea|performance|threshold|remission))",
        text,
        flags=re.I,
    )
    hits.extend(phrase_hits)
    return dedupe_keep_order(hits)

def choose_cluster_field(sentences: Sequence[str]) -> str:
    text = " ".join(sentences).lower()
    scores = {
        "participants": sum(1 for h in POP_HINTS if h in text),
        "interventions": sum(1 for h in INT_HINTS if h in text),
        "outcomes": sum(1 for h in OUT_HINTS if h in text),
    }
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "interventions"

class HybridDecomposedPipeline:
    def __init__(self, embedder_name: str = "all-MiniLM-L6-v2", n_clusters: int = 3):
        self.name = "Hybrid-Decomposed"
        self.embedder_name = embedder_name
        self.n_clusters = n_clusters
        self.embedder = None

    def train(self, train_data: List[Dict]) -> None:
        if SentenceTransformer is not None:
            self.embedder = SentenceTransformer(self.embedder_name)

    def extract(self, doc: Dict) -> Dict[str, List[str]]:
        text = doc["text"]
        sentences = split_sentences(text)
        if not sentences:
            return {e: [] for e in ELEMENTS}
        if len(sentences) < 3 or SentenceTransformer is None or KMeans is None:
            return self._fallback(sentences)
        try:
            if self.embedder is None:
                self.embedder = SentenceTransformer(self.embedder_name)
            X = self.embedder.encode(sentences, normalize_embeddings=True)
            km = KMeans(
                n_clusters=max(2, min(self.n_clusters, len(sentences))),
                random_state=0,
                n_init=8,
            )
            labels = km.fit_predict(X)
            cluster_to_sentences: Dict[int, List[str]] = defaultdict(list)
            for s, lab in zip(sentences, labels):
                cluster_to_sentences[int(lab)].append(s)
            buckets = {"participants": [], "interventions": [], "outcomes": []}
            for cluster_sents in cluster_to_sentences.values():
                buckets[choose_cluster_field(cluster_sents)].extend(cluster_sents)
            participants = [m for s in (buckets["participants"] or sentences[:2]) if (m := first_match(POPULATION_PATTERNS, s))]
            interventions = [m for s in (buckets["interventions"] or sentences) if (m := first_match(INTERVENTION_PATTERNS, s))]
            outcomes = extract_outcomes_from_text(" ".join(buckets["outcomes"] or sentences[-3:]))
            return {
                "participants": dedupe_keep_order(participants),
                "interventions": dedupe_keep_order(interventions),
                "outcomes": dedupe_keep_order(outcomes),
            }
        except Exception:
            return self._fallback(sentences)

    def _fallback(self, sentences: List[str]) -> Dict[str, List[str]]:
        buckets = {"participants": [], "interventions": [], "outcomes": []}
        for s in sentences:
            lab = classify_sentence_rule(s)
            if lab:
                buckets[lab].append(s)
        participants = [m for s in (buckets["participants"] or sentences[:2]) if (m := first_match(POPULATION_PATTERNS, s))]
        interventions = [m for s in (buckets["interventions"] or sentences) if (m := first_match(INTERVENTION_PATTERNS, s))]
        outcomes = extract_outcomes_from_text(" ".join(buckets["outcomes"] or sentences[-3:]))
        return {
            "participants": dedupe_keep_order(participants),
            "interventions": dedupe_keep_order(interventions),
            "outcomes": dedupe_keep_order(outcomes),
        }

def compute_token_overlap(predicted_spans: Sequence[str], gold_spans: Sequence[str]) -> Tuple[float, float, float]:
    pred_words = set()
    for span in predicted_spans:
        for w in span.lower().split():
            if w.isalpha():
                pred_words.add(w)
    gold_words = set()
    for span in gold_spans:
        for w in span.lower().split():
            if w.isalpha():
                gold_words.add(w)
    if not pred_words and not gold_words:
        return 1.0, 1.0, 1.0
    if not pred_words or not gold_words:
        return 0.0, 0.0, 0.0
    overlap = pred_words & gold_words
    precision = len(overlap) / len(pred_words)
    recall = len(overlap) / len(gold_words)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def evaluate_pipeline(pipeline, test_data: List[Dict], save_predictions: bool = True):
    results = {e: {"precisions": [], "recalls": [], "f1s": [], "coverage": 0} for e in ELEMENTS}
    all_predictions = []
    for idx, doc in enumerate(test_data):
        if idx % 20 == 0:
            print(f"      processing {idx+1}/{len(test_data)}...")
        preds = pipeline.extract(doc)
        if save_predictions:
            all_predictions.append({"pmid": doc["pmid"], "predictions": preds, "gold": doc["spans"]})
        for elem in ELEMENTS:
            gold = doc["spans"][elem]
            if not gold:
                continue
            p, r, f = compute_token_overlap(preds[elem], gold)
            results[elem]["precisions"].append(p)
            results[elem]["recalls"].append(r)
            results[elem]["f1s"].append(f)
            if len(preds[elem]) > 0:
                results[elem]["coverage"] += 1
    summary = {}
    for elem in ELEMENTS:
        n = len(results[elem]["f1s"])
        if n == 0:
            summary[elem] = {"precision": 0, "recall": 0, "f1": 0, "coverage": 0, "n": 0}
        else:
            summary[elem] = {
                "precision": round(float(np.mean(results[elem]["precisions"])), 4),
                "recall": round(float(np.mean(results[elem]["recalls"])), 4),
                "f1": round(float(np.mean(results[elem]["f1s"])), 4),
                "coverage": round(results[elem]["coverage"] / n, 4),
                "n": n,
            }
    return summary, all_predictions

def print_results_table(all_results: Dict[str, Dict]):
    print(f"\n{'='*88}")
    print("  EVALUATION RESULTS")
    print(f"{'='*88}")
    print(f"  {'Pipeline':<22s} {'Element':<16s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'Cov%':>7s}  {'N':>4s}")
    print(f"  {'-'*82}")
    for pname, summary in all_results.items():
        for i, elem in enumerate(ELEMENTS):
            s = summary[elem]
            label = pname if i == 0 else ""
            print(f"  {label:<22s} {elem:<16s} {s['precision']:>7.3f} {s['recall']:>7.3f} {s['f1']:>7.3f} {s['coverage']*100:>6.1f}%  {s['n']:>4d}")
        print(f"  {'-'*82}")
    print(f"\n  {'Pipeline':<22s} {'Macro-F1':>9s} {'Macro-Prec':>11s} {'Macro-Rec':>10s}")
    print(f"  {'-'*56}")
    for pname, summary in all_results.items():
        mf = np.mean([summary[e]["f1"] for e in ELEMENTS])
        mp = np.mean([summary[e]["precision"] for e in ELEMENTS])
        mr = np.mean([summary[e]["recall"] for e in ELEMENTS])
        print(f"  {pname:<22s} {mf:>9.3f} {mp:>11.3f} {mr:>10.3f}")

def main():
    train = load_json("cleaned_data/train.json")
    test = load_json("cleaned_data/test.json")
    pipe = HybridDecomposedPipeline()
    print("Training hybrid decomposed pipeline...")
    pipe.train(train)
    print("Evaluating on test set...")
    summary, predictions = evaluate_pipeline(pipe, test, save_predictions=True)
    all_results = {pipe.name: summary}
    print_results_table(all_results)
    output = {"summaries": all_results, "predictions": {pipe.name: predictions}}
    out_path = Path("hybrid_decomposed_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nAll results saved to: {out_path}")

if __name__ == "__main__":
    main()
