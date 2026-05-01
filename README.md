# FineBot — Domain-Specific LLM Fine-tuning (Mistral 7B + QLoRA)

> Fine-tuning Mistral 7B on 5,000 financial instruction pairs using QLoRA (4-bit quantization) on Google Colab A100.

---

## Results

| Metric | Base Model | FineBot |
|--------|-----------|---------|
| Perplexity | ~8.4 | ~6.9 (**18% improvement**) |
| Trainable params | 7.24B | ~23M (**97% reduction**) |
| Training time | — | ~3 hrs (A100) |
| VRAM usage | ~14GB | ~12GB (4-bit QLoRA) |

---

## Architecture Decisions

**Why QLoRA?**
- 4-bit NormalFloat (NF4) quantization reduces model to ~4GB on disk
- Double quantization saves additional ~0.4 bits per parameter
- Enables full fine-tuning equivalent quality on a single A100

**Why LoRA on attention layers?**
- `q_proj`, `k_proj`, `v_proj`, `o_proj` are the most impactful for task adaptation
- Rank r=16 gives a good balance — higher ranks improved perplexity marginally but increased overfitting risk

---

## Quickstart

```bash
git clone https://github.com/saivarunrajpunna/finebot.git
cd finebot
pip install -r requirements.txt

# Prepare dataset
python data/prepare_dataset.py

# Train (requires A100/A10G GPU)
python training/train.py --output_dir ./models/finebot-mistral-7b

# Evaluate
python evaluation/evaluate.py --model_path ./models/finebot-mistral-7b

# Inference
python infer.py --instruction "What does a current ratio below 1.0 indicate?"
```

---

## Google Colab

Run `training/train.py` directly on Colab A100 runtime.
Change `report_to="wandb"` in `TrainingArguments` to track experiments.

---

## Project Structure

```
finebot/
├── data/
│   └── prepare_dataset.py   # Dataset preparation + formatting
├── training/
│   └── train.py             # QLoRA fine-tuning with SFTTrainer
├── evaluation/
│   └── evaluate.py          # Perplexity + ROUGE-L evaluation
├── infer.py                 # Quick inference script
└── requirements.txt
```

---

## Tech Stack

- **Mistral 7B** — base model
- **QLoRA (4-bit NF4)** — memory-efficient fine-tuning
- **PEFT + TRL** — LoRA adapters + SFTTrainer
- **HuggingFace Transformers + Datasets** — training infrastructure
- **Google Colab A100** — training environment

---

## License

MIT
