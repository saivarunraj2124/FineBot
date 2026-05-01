"""
infer.py — Quick inference with the fine-tuned FineBot model.
"""
import torch
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "mistralai/Mistral-7B-v0.1"


def load_model(adapter_path: str):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto")
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return tokenizer, model


def ask(tokenizer, model, instruction: str, max_new_tokens: int = 300) -> str:
    prompt = (
        "Below is a financial analysis instruction. Write a precise and accurate response.\n\n"
        f"### Instruction:\n{instruction}\n\n### Response:\n"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    return decoded.split("### Response:")[-1].strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="./models/finebot-mistral-7b")
    parser.add_argument("--instruction", required=True)
    args = parser.parse_args()

    print("[infer] Loading model...")
    tok, mdl = load_model(args.adapter)
    print(f"[infer] Question: {args.instruction}\n")
    response = ask(tok, mdl, args.instruction)
    print(f"[infer] Answer:\n{response}")
