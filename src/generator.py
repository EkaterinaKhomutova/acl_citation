import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict
from tqdm import tqdm
import config
from prompt_builder import PROMPT_BUILDERS


class LLMGenerator:
    def __init__(self, model_name: str = config.MODEL_NAME, device: str = config.DEVICE):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True
        ).to(self.device)

        self.model.eval()

    def generate(self, prompt: str,
                 max_new_tokens: int = config.MAX_NEW_TOKENS,
                 temperature: float = config.TEMPERATURE,
                 top_p: float = config.TOP_P) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id
            )
        generated = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return generated.strip()

    def generate_batch(self, data: List[Dict], exp_type: str) -> List[str]:
        builder = PROMPT_BUILDERS.get(exp_type)
        if builder is None:
            raise ValueError(f"Unknown experiment type: {exp_type}")

        prompts = [builder(entry) for entry in data]
        generated_texts = []
        for prompt in tqdm(prompts, desc=f"Generating {exp_type}"):
            text = self.generate(prompt)
            generated_texts.append(text)
        return generated_texts