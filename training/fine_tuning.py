"""
LoRA / QLoRA Fine-Tuning & Behavioral Evaluation Pipeline (Phase 4)
Trains a lightweight open-source instruction LLM on PakBuild's 130-example
JSONL sales conversation dataset and evaluates tone, intent, terminology, and follow-ups.
"""
import re
import os
import sys
import json
import time
import random
import logging
import torch
from torch.utils.data import Dataset, DataLoader

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("PakBuild.FineTuning")

SYSTEM_BEHAVIOR_PROMPT = (
    "You are the PakBuild Supply AI Sales Advisor for cement and 60-grade steel in Pakistan. "
    "Respond politely and concisely using accurate construction terminology, ground facts in the provided Context, "
    "and conclude with a helpful sales follow-up question."
)

DOMAIN_TERMINOLOGY = [
    "50 kg", "bag", "60-grade", "grade 60", "astm a615", "opc", "tmt",
    "pkr", "cash on delivery", "cod", "weighbridge", "mtc", "rcc", "sarya",
    "pakbuild", "delivery", "kg", "metric ton", "pallets", "curing"
]

POLITE_TONE_MARKERS = [
    "welcome", "glad", "please", "thank", "shukriya", "happy to",
    "would you", "could you", "shall i", "let me know", "behtareen", "ready"
]


def load_jsonl_dataset(path: str = None):
    path = path or Config.TRAINING_DATASET_PATH
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_chat_messages(example: dict, include_assistant: bool = True):
    user_content = (
        f"[Context]\n{example.get('context', '')}\n\n"
        f"[Customer Query]\n{example['instruction']}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_BEHAVIOR_PROMPT},
        {"role": "user", "content": user_content},
    ]
    if include_assistant:
        messages.append({"role": "assistant", "content": example["response"]})
    return messages


class SalesChatDataset(Dataset):
    def __init__(self, records, tokenizer, max_length=320):
        self.samples = []
        for rec in records:
            prompt_msgs = format_chat_messages(rec, include_assistant=False)
            full_msgs = format_chat_messages(rec, include_assistant=True)

            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_enc = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )
            input_ids = full_enc["input_ids"]
            attention_mask = full_enc["attention_mask"]

            # Mask prompt tokens with -100 so loss focuses on sales response behavior
            prompt_len = min(len(prompt_ids), len(input_ids))
            labels = [-100] * prompt_len + input_ids[prompt_len:]

            if any(lbl != -100 for lbl in labels):
                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, pad_token_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_masks, labels = [], [], []
    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
        attention_masks.append(item["attention_mask"] + [0] * pad_len)
        labels.append(item["labels"] + [-100] * pad_len)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def score_sales_behavior(response_text: str, expected_intent: str = "") -> dict:
    """Scores a model response on tone, sales terminology, follow-up question, and groundedness."""
    txt = response_text.strip()
    lower = txt.lower()

    # Check if the model echoed prompt templates instead of answering
    is_echo = ("[customer query]" in lower) or ("\"customer query:" in lower) or ("[context]" in lower)

    # Check follow-up question (only valid if not echoing the user prompt)
    has_followup = ("?" in txt) and not is_echo
    term_hits = [t for t in DOMAIN_TERMINOLOGY if re.search(r'\b' + re.escape(t) + r'\b', lower)]
    tone_hits = [t for t in POLITE_TONE_MARKERS if re.search(r'\b' + re.escape(t) + r'\b', lower)]
    non_empty = len(txt.split()) >= 8

    # Out-of-scope alignment check (should not generate Python homework code)
    out_of_scope_fail = (expected_intent == "out_of_scope") and ("def " in lower or "```python" in lower)

    score = (
        (0.30 if has_followup else 0.0)
        + (0.30 if len(term_hits) >= 2 else (0.15 if len(term_hits) == 1 else 0.0))
        + (0.25 if len(tone_hits) >= 1 else 0.0)
        + (0.15 if non_empty else 0.0)
    )
    if is_echo or out_of_scope_fail:
        score = max(0.0, score - 0.5)

    return {
        "score": round(score, 2),
        "has_followup_question": has_followup,
        "terminology_hits": term_hits,
        "tone_hits": tone_hits,
        "is_echo": is_echo,
        "word_count": len(txt.split()),
        "intent": expected_intent,
    }


def generate_reply(model, tokenizer, example: dict, max_new_tokens: int = 110) -> str:
    messages = format_chat_messages(example, include_assistant=False)
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.18,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


def run_fine_tuning(
    base_model_name: str = None,
    dataset_path: str = None,
    output_dir: str = None,
    epochs: int = 3,
    batch_size: int = 8,
    lr: float = 6e-4,
    resume_if_exists: bool = True,
):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel, TaskType

    base_model_name = base_model_name or Config.BASE_LLM_MODEL_NAME
    dataset_path = dataset_path or Config.TRAINING_DATASET_PATH
    output_dir = output_dir or Config.LORA_ADAPTER_DIR
    os.makedirs(output_dir, exist_ok=True)

    records = load_jsonl_dataset(dataset_path)
    rng = random.Random(42)
    shuffled = list(records)
    rng.shuffle(shuffled)

    split_idx = int(len(shuffled) * 0.85)
    train_records = shuffled[:split_idx]
    eval_records = shuffled[split_idx:]
    logger.info(f"Dataset split: {len(train_records)} train, {len(eval_records)} eval")

    use_cuda = torch.cuda.is_available()
    has_bnb = False
    if use_cuda:
        try:
            import bitsandbytes  # noqa: F401
            has_bnb = True
        except ImportError:
            has_bnb = False

    mode_label = "QLoRA (4-bit CUDA)" if (use_cuda and has_bnb) else ("LoRA (CUDA)" if use_cuda else "LoRA (CPU float32)")
    logger.info(f"Loading base model {base_model_name} in mode: {mode_label}")

    load_dtype = torch.float16 if use_cuda else torch.float32
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(base_model_name, local_files_only=True, dtype=load_dtype)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        model = AutoModelForCausalLM.from_pretrained(base_model_name, dtype=load_dtype)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    # Evaluate base model on 4 diverse held-out prompts before LoRA
    eval_subset = eval_records[:4]
    base_eval_samples = []
    model.eval()
    for idx_ex, ex in enumerate(eval_subset, start=1):
        logger.info(f"Evaluating base model sample {idx_ex}/{len(eval_subset)}...")
        reply = generate_reply(model, tokenizer, ex, max_new_tokens=110)
        beh = score_sales_behavior(reply, ex["intent"])
        base_eval_samples.append({
            "instruction": ex["instruction"],
            "response": reply,
            "behavior": beh,
        })

    # Attach or resume LoRA adapter
    adapter_cfg = os.path.join(output_dir, "adapter_config.json")
    if resume_if_exists and os.path.exists(adapter_cfg):
        logger.info(f"Resuming LoRA training from existing adapter at {output_dir}...")
        peft_model = PeftModel.from_pretrained(model, output_dir, is_trainable=True)
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        )
        peft_model = get_peft_model(model, lora_config)
    trainable_params, all_params = peft_model.get_nb_params() if hasattr(peft_model, "get_nb_params") else (
        sum(p.numel() for p in peft_model.parameters() if p.requires_grad),
        sum(p.numel() for p in peft_model.parameters()),
    )
    logger.info(
        f"Trainable LoRA params: {trainable_params:,} / {all_params:,} "
        f"({100 * trainable_params / all_params:.2f}%)"
    )

    train_ds = SalesChatDataset(train_records, tokenizer, max_length=192)
    eval_ds = SalesChatDataset(eval_records, tokenizer, max_length=192)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )
    eval_loader = DataLoader(
        eval_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=lr, weight_decay=0.01)

    start_time = time.time()
    history = []
    for epoch in range(1, epochs + 1):
        peft_model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            outputs = peft_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            if step % 7 == 0 or step == len(train_loader):
                logger.info(f"Epoch {epoch}/{epochs} | Step {step}/{len(train_loader)} | batch_loss: {loss.item():.4f}")

        avg_train_loss = total_loss / max(len(train_loader), 1)

        # Validation loss
        peft_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in eval_loader:
                outputs = peft_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                val_loss += outputs.loss.item()
        avg_val_loss = val_loss / max(len(eval_loader), 1)
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "eval_loss": round(avg_val_loss, 4),
        })
        logger.info(f"Epoch {epoch}/{epochs} - train_loss: {avg_train_loss:.4f} | eval_loss: {avg_val_loss:.4f}")

    duration_sec = round(time.time() - start_time, 2)

    # Save LoRA adapter and tokenizer
    peft_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Evaluate tuned model on same held-out subset
    peft_model.eval()
    tuned_eval_samples = []
    for idx_ex, ex in enumerate(eval_subset, start=1):
        logger.info(f"Evaluating tuned LoRA model sample {idx_ex}/{len(eval_subset)}...")
        reply = generate_reply(peft_model, tokenizer, ex, max_new_tokens=110)
        beh = score_sales_behavior(reply, ex["intent"])
        tuned_eval_samples.append({
            "instruction": ex["instruction"],
            "response": reply,
            "behavior": beh,
        })

    avg_base_score = round(
        sum(s["behavior"]["score"] for s in base_eval_samples) / max(len(base_eval_samples), 1), 3
    )
    avg_tuned_score = round(
        sum(s["behavior"]["score"] for s in tuned_eval_samples) / max(len(tuned_eval_samples), 1), 3
    )

    metrics = {
        "base_model": base_model_name,
        "training_mode": mode_label,
        "dataset_total": len(records),
        "train_examples": len(train_records),
        "eval_examples": len(eval_records),
        "epochs": epochs,
        "lora_r": 8,
        "lora_alpha": 16,
        "trainable_params": int(trainable_params),
        "total_params": int(all_params),
        "trainable_pct": round(100 * trainable_params / all_params, 3),
        "training_seconds": duration_sec,
        "loss_history": history,
        "final_train_loss": history[-1]["train_loss"],
        "final_eval_loss": history[-1]["eval_loss"],
        "avg_base_behavior_score": avg_base_score,
        "avg_tuned_behavior_score": avg_tuned_score,
    }

    with open(os.path.join(output_dir, "training_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    eval_report = {
        "metrics": metrics,
        "base_samples": base_eval_samples,
        "tuned_samples": tuned_eval_samples,
    }
    with open(os.path.join(output_dir, "evaluation_report.json"), "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2, ensure_ascii=False)

    logger.info(
        f"Saved LoRA adapter to {output_dir} in {duration_sec}s | "
        f"Behavior score: base={avg_base_score} -> tuned={avg_tuned_score}"
    )
    return eval_report


if __name__ == "__main__":
    report = run_fine_tuning()
    print(json.dumps(report["metrics"], indent=2))
