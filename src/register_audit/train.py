"""LoRA fine-tuning of the counsellor-side adapters (TRL ``SFTTrainer``).

Reads one YAML config from ``configs/sft/`` and the training pool written by
``register_audit.sft_data``. Each sample is split into a prompt (system
prompt, earlier turns, open counsellor label) and a completion (the target
counsellor turn); ``completion_only_loss`` masks the prompt, so only
counsellor turns contribute to the loss while client turns stay visible.

Prompt format (all families except Ministral-8B)::

    {system prompt}


    User: {client turn}
    Counsellor: {counsellor turn}
    ...
    Counsellor:

The completion starts with a space, so the token boundary after the label is
the same whether the prompt is tokenised alone or with the completion. Prompts
longer than ``max_seq_length`` lose their oldest turns; the target turn is
never cut. Ministral-8B (``use_native_chat_template: true``) uses the model's
own chat template instead; a conversation opening with a counsellor turn gets
a short neutral client turn in front, because the template requires strict
alternation.

The effective batch size in the config is kept; its split into per-device
batch and accumulation steps follows the free GPU memory
(``register_audit.vram``) unless ``--no-batch-autotune`` is given.

Usage::

    python -m register_audit.train --config configs/sft/mis24b_instruct_professional.yaml
    # short check run
    python -m register_audit.train --config ... --max-steps 20 --limit-train-samples 200

Requires a CUDA GPU (bitsandbytes NF4 for the quantised configs).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

PLACEHOLDER_DE = "Hallo, ich bräuchte Ihre Unterstützung."
PLACEHOLDER_EN = "Hello, I'd like some support."


def _is_german_source(corpus: str) -> bool:
    return corpus.endswith("-de") or (corpus.startswith("gemco-") and not corpus.endswith("-en"))


def render_prompt_completion(sample: dict, cfg: dict, tokenizer=None) -> dict:
    """``{"prompt", "completion"}`` strings for one training sample."""
    system_prompt = sample["system_prompt"]
    turns = [m for m in sample["messages"] if m["role"] != "system"]
    history, target = turns[:-1], turns[-1]

    if cfg.get("use_native_chat_template"):
        if tokenizer is None:
            raise ValueError("use_native_chat_template requires the tokenizer")
        chat = [{"role": "system", "content": system_prompt}] + history
        if history and history[0]["role"] == "assistant":
            placeholder = (PLACEHOLDER_DE if _is_german_source(sample.get("source_corpus", ""))
                           else PLACEHOLDER_EN)
            chat = ([{"role": "system", "content": system_prompt},
                     {"role": "user", "content": placeholder}] + history)
        prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt, "completion": target["content"]}

    parts = [system_prompt, "", ""]
    for m in history:
        tmpl = cfg["turn_template_user"] if m["role"] == "user" else cfg["turn_template_assistant"]
        parts.append(tmpl.replace("{{content}}", m["content"]).rstrip("\n"))
    parts.append(cfg["response_template"].rstrip())
    return {"prompt": "\n".join(parts), "completion": " " + target["content"]}


def left_truncate_prompt(prompt: str, completion: str, tokenizer, max_length: int,
                         response_template: str) -> tuple[str, bool]:
    """Drop the oldest turns until prompt plus completion fit ``max_length`` tokens.

    Applies to the plain-transcript format only (the label must sit on its own
    line); other prompts are left to the trainer's right truncation.
    """
    if len(tokenizer(prompt + completion, add_special_tokens=False).input_ids) <= max_length:
        return prompt, False
    lines = prompt.split("\n")
    matches = [i for i, line in enumerate(lines) if line == response_template]
    if not matches:
        return prompt, False
    tail_idx = max(matches)
    head, tail, middle = lines[:3], lines[tail_idx:], lines[3:tail_idx]
    completion_tokens = len(tokenizer(completion, add_special_tokens=False).input_ids)
    head_tail_tokens = len(tokenizer("\n".join(head + [""] + tail), add_special_tokens=False).input_ids)
    budget = max_length - head_tail_tokens - completion_tokens - 8
    kept: list[str] = []
    used = 0
    for line in reversed(middle):
        n = len(tokenizer(line + "\n", add_special_tokens=False).input_ids)
        if used + n > budget:
            break
        kept.insert(0, line)
        used += n
    return "\n".join(head + kept + tail), True


def load_pairs(path: str, cfg: dict, tokenizer, limit: int | None = None):
    from datasets import Dataset

    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if limit:
        rows = rows[:limit]
    pairs = [render_prompt_completion(r, cfg, tokenizer) for r in rows]
    max_len = cfg["training"]["max_seq_length"]
    n_trunc = 0
    for p in pairs:
        p["prompt"], cut = left_truncate_prompt(p["prompt"], p["completion"], tokenizer, max_len,
                                                cfg["response_template"].rstrip())
        n_trunc += cut
    print(f"[data] {len(pairs)} samples, {n_trunc} left-truncated to {max_len} tokens", flush=True)
    return Dataset.from_list(pairs)


def load_base_model(cfg: dict):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    quant = cfg.get("quantization") or {}
    mode = quant.get("mode")
    kwargs: dict = {
        "revision": cfg.get("model_revision", "main"),
        "torch_dtype": torch.bfloat16 if cfg["training"]["precision"] == "bf16" else torch.float32,
        "device_map": "balanced" if torch.cuda.device_count() > 1 else "auto",
        "attn_implementation": "sdpa",
    }
    if mode in ("4bit", "8bit"):
        from transformers import BitsAndBytesConfig

        kwargs.pop("torch_dtype")
        kwargs["quantization_config"] = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=quant.get("bnb_4bit_quant_type", "nf4"),
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=quant.get("bnb_4bit_use_double_quant", True),
            ) if mode == "4bit" else BitsAndBytesConfig(load_in_8bit=True)
        )
    arches = AutoConfig.from_pretrained(cfg["base_model"], revision=kwargs["revision"]).architectures or []
    if "Gemma3ForConditionalGeneration" in arches:
        # Gemma-3 4B/12B: multimodal wrapper; the vision tower stays frozen.
        from transformers import Gemma3ForConditionalGeneration as cls
    elif "Mistral3ForConditionalGeneration" in arches:
        from transformers import Mistral3ForConditionalGeneration as cls
    else:
        cls = AutoModelForCausalLM
    model = cls.from_pretrained(cfg["base_model"], **kwargs)
    if mode in ("4bit", "8bit"):
        # freeze the quantised backbone; only the LoRA weights added next train
        for p in model.parameters():
            p.requires_grad = False
    model.config.use_cache = False
    if cfg["training"].get("gradient_checkpointing"):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--train-jsonl", default=None, help="override train_jsonl from the config")
    ap.add_argument("--output-dir", default=None, help="override output_dir from the config")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--limit-train-samples", type=int, default=None)
    ap.add_argument("--no-batch-autotune", action="store_true",
                    help="use per-device batch and accumulation steps exactly as configured")
    ap.add_argument("--resume-from-checkpoint", default=None,
                    help="checkpoint directory, or 'auto' for the latest in output_dir")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tr = cfg["training"]
    train_path = args.train_jsonl or cfg["train_jsonl"]
    output_dir = args.output_dir or cfg["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if not args.no_batch_autotune:
        from .vram import batch_config

        bc = batch_config(max_seq_len=tr["max_seq_length"],
                          target_effective_batch=tr["per_device_train_batch_size"]
                          * tr["gradient_accumulation_steps"],
                          model_vram_gb=cfg.get("model_vram_gb", 10.0))
        tr["per_device_train_batch_size"] = bc["batch_size"]
        tr["gradient_accumulation_steps"] = bc["gradient_accumulation_steps"]

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds = load_pairs(train_path, cfg, tokenizer, args.limit_train_samples)

    model = load_base_model(cfg)
    lora = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], bias=lora["bias"], task_type=lora["task_type"],
    ))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] trainable LoRA parameters: {n_train / 1e6:.1f}M", flush=True)

    log = cfg["logging"]
    sft_cfg = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=tr["per_device_train_batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=tr["learning_rate"],
        lr_scheduler_type=tr["lr_scheduler_type"],
        warmup_ratio=tr["warmup_ratio"],
        num_train_epochs=tr["num_train_epochs"] if not args.max_steps else 1,
        max_steps=args.max_steps or -1,
        weight_decay=tr["weight_decay"],
        max_grad_norm=tr["max_grad_norm"],
        optim=tr["optim"],
        bf16=tr["precision"] == "bf16",
        gradient_checkpointing=tr["gradient_checkpointing"],
        logging_steps=log["logging_steps"],
        save_steps=log["save_steps"],
        save_total_limit=log["save_total_limit"],
        report_to=log["report_to"],
        seed=tr["seed"],
        run_name=cfg["run_name"],
        max_length=tr["max_seq_length"],
        packing=tr["packing"],
        completion_only_loss=True,
        remove_unused_columns=False,
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, args=sft_cfg)
    print(f"[train] effective batch {tr['per_device_train_batch_size']} x "
          f"{tr['gradient_accumulation_steps']}", flush=True)

    resume = args.resume_from_checkpoint
    if resume and resume.lower() == "auto":
        ckpts = sorted(Path(output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        resume = str(ckpts[-1]) if ckpts else None
    t0 = time.monotonic()
    trainer.train(resume_from_checkpoint=resume) if resume else trainer.train()
    print(f"[train] {time.monotonic() - t0:.0f}s", flush=True)
    trainer.save_model(output_dir)
    print(f"[train] adapter saved to {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
