import pandas as pd
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util
from typing import List, Dict

def compute_rouge(references: List[str], predictions: List[str]) -> Dict:
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
    for ref, pred in zip(references, predictions):
        score = scorer.score(ref, pred)
        for key in scores:
            scores[key].append(score[key].fmeasure)
    avg = {k: sum(v)/len(v) for k, v in scores.items()}
    return avg

def compute_bertscore_similarity(references: List[str], predictions: List[str],
                                 model_name='bert-base-uncased') -> Dict:
    """Использует sentence‑transformers для косинусного сходства (быстрая замена BERTScore)."""
    model = SentenceTransformer(model_name)
    ref_emb = model.encode(references, convert_to_tensor=True)
    pred_emb = model.encode(predictions, convert_to_tensor=True)
    cos_scores = util.cos_sim(ref_emb, pred_emb).diag().cpu().tolist()
    avg_score = sum(cos_scores) / len(cos_scores)
    return {"BERTScore_approx": avg_score}

def evaluate_experiment(output_file: str, references: List[str]) -> Dict:
    df = pd.read_csv(output_file, sep='\t')
    predictions = df['generated'].tolist()
    rouge_scores = compute_rouge(references, predictions)
    bert_scores = compute_bertscore_similarity(references, predictions)
    return {**rouge_scores, **bert_scores}