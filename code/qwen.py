from common import CUTOFF, MAX_NEW_TOKENS, SYSTEM, student_prompt


def load_tokenizer(model):
    from llamafactory.data.template import TEMPLATES
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model)
    TEMPLATES["qwen"].fix_special_tokens(tokenizer)
    return tokenizer


def encode_example(tokenizer, text, g, target=""):
    from llamafactory.data.template import TEMPLATES

    def encode(passage):
        prompt = student_prompt(passage, g)
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}]
        source, answer = TEMPLATES["qwen"].encode_oneturn(tokenizer, messages, system=SYSTEM)
        return prompt, source, answer

    prompt, source, answer = encode(text)
    if len(answer) > MAX_NEW_TOKENS:
        raise ValueError(
            f"Boundary {g}: shorten the teacher output to fit {MAX_NEW_TOKENS} tokens."
        )
    budget = CUTOFF - MAX_NEW_TOKENS
    if len(source) > budget:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        while len(source) > budget:
            tokens = tokens[: max(0, len(tokens) - (len(source) - budget))]
            if not tokens:
                raise ValueError("Instruction alone exceeds the prompt budget.")
            prompt, source, answer = encode(
                tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
            )
    return prompt, source


class LocalExperts:
    def __init__(self, directory, model, grades, cpu=False):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        self.tokenizer = load_tokenizer(model)
        self.device = "cuda" if torch.cuda.is_available() and not cpu else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype)
        self.model = PeftModel.from_pretrained(
            base, str(directory / "boundary_1"), adapter_name="g1"
        )
        for g in range(2, grades):
            self.model.load_adapter(str(directory / f"boundary_{g}"), adapter_name=f"g{g}")
        self.model.to(self.device).eval()

    def __call__(self, text, g):
        import torch

        _, ids = encode_example(self.tokenizer, text, g)
        self.model.set_adapter(f"g{g}")
        self.model.requires_grad_(False)
        inputs = torch.tensor([ids], device=self.device)
        with torch.inference_mode():
            generated = self.model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )[0, len(ids) :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
