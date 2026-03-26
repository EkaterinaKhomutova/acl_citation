import pandas as pd
from typing import Dict, List, Tuple
import config

def load_related_work_data(filepath: str) -> pd.DataFrame:
    """
    Загружает основной датасет и разворачивает строки, если в одной строке несколько цитируемых.
    Ожидаемые колонки: acl_id (citing), cited_papers_acl_ids (список через запятую),
    abstract (citing), cited_papers_abstracts (список через запятую), paragraph (reference).
    """
    df = pd.read_csv(filepath, sep='\t')

    rows = []
    for _, row in df.iterrows():
        citing_id = row['acl_id']
        citing_abstract = row['abstract']
        reference_paragraph = row['paragraph']

        cited_ids_str = row.get('cited_papers_acl_ids', '')
        cited_abstracts_str = row.get('cited_papers_abstracts', '')
        
        if pd.isna(cited_ids_str) or cited_ids_str == '':
            continue
    
        cited_ids = [x.strip() for x in cited_ids_str.split(',')]
        cited_abstracts = [x.strip() for x in cited_abstracts_str.split(',')] if not pd.isna(cited_abstracts_str) else [''] * len(cited_ids)
        
        if len(cited_abstracts) < len(cited_ids):
            cited_abstracts += [''] * (len(cited_ids) - len(cited_abstracts))
        
        for cited_id, cited_abs in zip(cited_ids, cited_abstracts):
            rows.append({
                'citing_id': citing_id,
                'cited_id': cited_id,
                'citing_abstract': citing_abstract,
                'cited_abstract': cited_abs,
                'reference_paragraph': reference_paragraph
            })
    
    new_df = pd.DataFrame(rows)
    return new_df

def load_intents(filepath: str) -> Dict[str, str]:
    """
    Загружает интенты из intentions.tsv.
    """
    df = pd.read_csv(filepath, sep='\t')
    intent_dict = {}
    for _, row in df.iterrows():
        key = row['instance'].strip()
        intent = row['intent']
        intent_dict[key] = intent
    return intent_dict

def load_examples(filepath: str) -> Dict[str, List[str]]:
    """
    Загружает примеры цитирований.
    Ожидаемые колонки: citing_acl_id, cited_acl_id, sentence.
    """
    df = pd.read_csv(filepath, sep='\t')
    examples = {}
    for _, row in df.iterrows():
        key = f"{row['citing_acl_id']}_{row['cited_acl_id']}"
        sentence = row['sentence']
        if key not in examples:
            examples[key] = []
        examples[key].append(sentence)
    return examples

def get_data_for_generation(num_samples: int = 20) -> List[Dict]:
    """
    Возвращает список примеров для генерации, объединяя данные из трёх файлов.
    """
    df = load_related_work_data(config.INPUT_FILE)
    intents = load_intents(config.INTENT_FILE)
    examples = load_examples(config.EXAMPLE_FILE)
    
    data = []
    for _, row in df.head(num_samples).iterrows():
        citing_id = row['citing_id']
        cited_id = row['cited_id']
        key = f"{citing_id}_{cited_id}"
        
        entry = {
            "citing_abstract": row['citing_abstract'],
            "cited_abstract": row['cited_abstract'],
            "reference_paragraph": row['reference_paragraph'],
            "intent": intents.get(key, ""),
            "examples": examples.get(key, [])
        }
        data.append(entry)
    return data