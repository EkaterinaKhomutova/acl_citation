import streamlit as st
import sys
sys.path.append("src")
from generator import LLMGenerator
from prompt_builder import build_prompt_with_intent_example, build_prompt_baseline
import config

st.set_page_config(page_title="Citation Text Generator", layout="centered")
st.title("Citation Text Generator")
st.markdown("Генерирует абзац цитирования для related work на основе аннотаций и цели цитирования.")

@st.cache_resource
def load_generator():
    return LLMGenerator(model_name=config.MODEL_NAME, device=config.DEVICE)

generator = load_generator()

citing_abs = st.text_area("Аннотация цитирующей работы", height=150)
cited_abs = st.text_area("Аннотация цитируемой работы", height=150)
intent = st.text_input("Цель цитирования (intent)", placeholder="e.g., This paper introduces a new benchmark...")
use_examples = st.checkbox("Использовать примеры (если есть)", value=True)

if st.button("Сгенерировать"):
    if not citing_abs or not cited_abs:
        st.error("Заполните обе аннотации.")
    else:
        entry = {
            "citing_abstract": citing_abs,
            "cited_abstract": cited_abs,
            "intent": intent,
            "examples": []
        }
        if intent and use_examples:
            prompt = build_prompt_with_intent_example(entry)
        else:
            prompt = build_prompt_baseline(entry)

        with st.spinner("Генерация..."):
            generated = generator.generate(prompt)
        st.subheader("Сгенерированный абзац")
        st.write(generated)