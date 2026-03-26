from typing import Dict, List

def build_prompt_with_intent_example(entry: Dict) -> str:
    """Промпт с интентом и примерами (аналог type‑6 у авторов)."""
    citing_abs = entry["citing_abstract"]
    cited_abs = entry["cited_abstract"]
    intent = entry["intent"]
    examples = entry["examples"]

    prompt = f"""Write a paragraph that cites the following paper in a related work section.

Citing paper abstract:
{citing_abs}

Cited paper abstract:
{cited_abs}

Cite with the following intention: {intent}
"""
    if examples:
        prompt += "\nHere is an example of how to cite in related work:\n"
        for ex in examples[:2]:
            prompt += f"- {ex}\n"

    prompt += "\nNow generate the paragraph:"
    return prompt

def build_prompt_baseline(entry: Dict) -> str:
    """Базовый промпт без интента (аналог type‑2 у авторов)."""
    citing_abs = entry["citing_abstract"]
    cited_abs = entry["cited_abstract"]
    examples = entry["examples"]

    prompt = f"""Write a paragraph that cites the following paper in a related work section.

Citing paper abstract:
{citing_abs}

Cited paper abstract:
{cited_abs}
"""
    if examples:
        prompt += "\nHere is an example of how to cite in related work:\n"
        for ex in examples[:2]:
            prompt += f"- {ex}\n"

    prompt += "\nNow generate the paragraph:"
    return prompt

PROMPT_BUILDERS = {
    "with_intent_example": build_prompt_with_intent_example,
    "baseline_no_intent": build_prompt_baseline,
}