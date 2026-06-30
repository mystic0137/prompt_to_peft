"""QLoRA fine-tuning of a base model on the targeted SFT dataset.

4-bit nf4 base + LoRA adapters on the attention projections, trained with TRL's
SFTTrainer. Tuned conservatively for an 8 GB GPU (batch 1 + grad accumulation).
Not run automatically — invoke after Phase-1 comparison picks the target class.

    python -m src.peft.train_qlora --model llama --epochs 1
"""
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from src.config import DATASET_DIR, FINETUNED_DIR
from src.eval.models import get_spec

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def train(model_key: str = "llama", target_tag: str = "fallback", epochs: int = 1,
          r: int = 16, alpha: int = 32, dropout: float = 0.05, lr: float = 2e-4,
          batch_size: int = 1, grad_accum: int = 8, assistant_only_loss: bool = False,
          out_dir: str | None = None):
    spec = get_spec(model_key)
    train_path = os.path.join(DATASET_DIR, "sft_train.jsonl")
    val_path = os.path.join(DATASET_DIR, "sft_val.jsonl")
    if out_dir is None:
        out_dir = os.path.join(FINETUNED_DIR, f"{model_key}-lora-{target_tag}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(spec.path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )

    dataset = load_dataset("json", data_files={"train": train_path, "validation": val_path})

    sft_config = SFTConfig(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        bf16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        gradient_checkpointing=True,
        assistant_only_loss=assistant_only_loss,
        model_init_kwargs={"quantization_config": bnb_config, "dtype": torch.bfloat16,
                           "device_map": "auto"},
    )

    trainer = SFTTrainer(
        model=spec.path,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    # prepare_model_for_kbit_training is applied by SFTTrainer when a quantized
    # model + peft_config are provided; kept importable for manual loops.
    _ = prepare_model_for_kbit_training

    trainer.train()
    trainer.save_model(out_dir)
    print(f"Saved adapter to {out_dir}")
    return out_dir


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama")
    parser.add_argument("--target-tag", default="fallback")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--assistant-only-loss", action="store_true")
    args = parser.parse_args()
    train(model_key=args.model, target_tag=args.target_tag, epochs=args.epochs,
          assistant_only_loss=args.assistant_only_loss)
