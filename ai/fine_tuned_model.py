"""
Loader and inference wrapper for the LoRA fine-tuned PakBuild Sales Model (Phase 4).
Note: Fine-tuning adapts conversational style, sales terminology, and follow-up behavior;
facts, live prices, and policy details continue to come from RAG/database lookups.
"""
import os
import json
import logging
import torch
from config import Config
from training.fine_tuning import SYSTEM_BEHAVIOR_PROMPT, score_sales_behavior

logger = logging.getLogger("PakBuild.FineTunedModel")


class FineTunedSalesModel:
    _model = None
    _tokenizer = None
    _loaded_dir = None

    @classmethod
    def is_adapter_available(cls, adapter_dir: str = None) -> bool:
        target = adapter_dir or Config.LORA_ADAPTER_DIR
        return os.path.exists(os.path.join(target, "adapter_config.json"))

    @classmethod
    def get_metrics(cls, adapter_dir: str = None) -> dict:
        target = adapter_dir or Config.LORA_ADAPTER_DIR
        metrics_path = os.path.join(target, "training_metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"adapter_available": False}

    @classmethod
    def get_evaluation_report(cls, adapter_dir: str = None) -> dict:
        target = adapter_dir or Config.LORA_ADAPTER_DIR
        report_path = os.path.join(target, "evaluation_report.json")
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    @classmethod
    def load(cls, adapter_dir: str = None):
        target = adapter_dir or Config.LORA_ADAPTER_DIR
        if cls._model is not None and cls._loaded_dir == target:
            return cls._model, cls._tokenizer

        if not cls.is_adapter_available(target):
            raise FileNotFoundError(f"LoRA adapter not found at {target}. Run training/fine_tuning.py first.")

        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel

        base_name = Config.BASE_LLM_MODEL_NAME
        metrics = cls.get_metrics(target)
        if metrics.get("base_model"):
            base_name = metrics["base_model"]

        logger.info(f"Loading base model ({base_name}) + LoRA adapter ({target})...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_name, local_files_only=True)

        load_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        base_model = AutoModelForCausalLM.from_pretrained(base_name, local_files_only=True, dtype=load_dtype)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            base_model.config.pad_token_id = tokenizer.eos_token_id

        peft_model = PeftModel.from_pretrained(base_model, target)
        peft_model.eval()

        cls._model = peft_model
        cls._tokenizer = tokenizer
        cls._loaded_dir = target
        return cls._model, cls._tokenizer

    @classmethod
    def generate(cls, query: str, rag_context: str = "", max_new_tokens: int = 55) -> str:
        model, tokenizer = cls.load()

        context_block = rag_context.strip() if rag_context else (
            "Catalog: Falcon Cement (50 kg bag, PKR 2,500), Lucky Cement (50 kg bag, PKR 2,300), "
            "Amreli Steel 60-grade (kg, PKR 285), Naveena Steel 60-grade (kg, PKR 280). Cash on Delivery."
        )
        user_content = f"[Context]\n{context_block}\n\n[Customer Query]\n{query.strip()}"
        messages = [
            {"role": "system", "content": SYSTEM_BEHAVIOR_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.12,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    @classmethod
    def evaluate_response(cls, response_text: str, intent: str = "") -> dict:
        return score_sales_behavior(response_text, intent)
