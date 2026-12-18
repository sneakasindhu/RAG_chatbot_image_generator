import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import config


class LLM:
    def __init__(self):
        path = config.LOCAL_MODEL_DIR if os.path.isdir(config.LOCAL_MODEL_DIR) else config.FALLBACK_MODEL
        print(f"[LLM] loading {path} ...")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
        self.model.eval()

    def count_tokens(self, text):
        return len(self.tok.encode(text))

    def truncate(self, text, max_tokens):
        ids = self.tok.encode(text)
        if len(ids) <= max_tokens:
            return text
        return self.tok.decode(ids[:max_tokens])

    def generate(self, messages, creative=False):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt")
        kwargs = dict(max_new_tokens=config.MAX_NEW_TOKENS,
                      repetition_penalty=1.1,
                      pad_token_id=self.tok.eos_token_id)
        if creative:
            kwargs.update(do_sample=True, temperature=0.7, top_p=0.9)
        else:
            kwargs.update(do_sample=False)
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        return self.tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
