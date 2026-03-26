import pandas as pd
from typing import List, Dict

def save_generations(data: List[Dict], generated_texts: List[str], output_file: str):
    """Сохраняет входные данные и сгенерированные тексты в TSV."""
    rows = []
    for entry, text in zip(data, generated_texts):
        rows.append({
            "citing_abstract": entry["citing_abstract"],
            "cited_abstract": entry["cited_abstract"],
            "intent": entry["intent"],
            "reference": entry["reference_paragraph"],
            "generated": text
        })
    df = pd.DataFrame(rows)
    df.to_csv(output_file, sep='\t', index=False)