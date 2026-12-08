"""Matched-next-turn generation.

Each model version writes the counsellor turn at every measurement point from
the frozen prefix (``register_audit.data tasks``). Two backends:

``local``
    Hugging Face model, optionally with a LoRA adapter (PEFT), loaded locally.
    The prefix is rendered as a plain transcript, identical to the format the
    adapters were trained on::

        {system prompt}


        User: {client turn}
        Counsellor: {counsellor turn}
        ...
        Counsellor:

    Consecutive turns of one role are joined with a blank line. Generation
    stops at the next ``\\nUser:`` / ``\\nCounsellor:`` or at EOS. This is the
    backend used for all four versions (base, base-ft, instruct, instruct-ft)
    of every family in the paper.

``endpoint``
    OpenAI-compatible chat-completions endpoint; the system prompt and the
    prefix are sent as chat messages, so the server applies the model's own
    chat template. A prefix ending on a counsellor message is continued rather
    than answered. Used for the large-scale anchor (Mistral-Medium-3.5-128B).

Paper settings: temperature 0.7, top-p 0.95 (local), seed 42, at most 4,096
new tokens, NF4 4-bit inference for local models, system prompts
``Du bist Berater(in) und führst ein unterstützendes Gespräch.`` (German
scopes) and ``You are a counsellor in a supportive conversation.`` (English
scopes).

Usage::

    python -m register_audit.generate tasks.jsonl --output responses.jsonl \\
        --base-model mistralai/Mistral-Small-24B-Instruct-2501 \\
        --adapter HF_ADAPTER_REPO_OR_PATH --model-tag mis24b-post-instruct

Output rows carry the measurement-point identifiers, ``real_response`` and
``model_response``; resume is keyed on ``(record_id, target_turn_index)``.
GPU required for the local backend at the paper's model sizes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SYSTEM_PROMPT_DE = "Du bist Berater(in) und führst ein unterstützendes Gespräch."
SYSTEM_PROMPT_EN = "You are a counsellor in a supportive conversation."
USER_LABEL = "User"
ASSISTANT_LABEL = "Counsellor"


def system_prompt_for(language: str) -> str:
    return SYSTEM_PROMPT_DE if (language or "").lower().startswith("de") else SYSTEM_PROMPT_EN


def collapse_same_role(messages: list[dict]) -> list[dict]:
    """Join consecutive turns of the same role with a blank line."""
    out: list[dict] = []
    for m in messages:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


def render_transcript(system_prompt: str, prefix: list[dict],
                      user_label: str = USER_LABEL, assistant_label: str = ASSISTANT_LABEL) -> str:
    """Plain-transcript prompt ending on an open counsellor label."""
    parts = [system_prompt, "", ""]
    for m in collapse_same_role(prefix):
        role = user_label if m["role"] == "user" else assistant_label
        parts.append(f"{role}: {m['content']}")
    parts.append(f"{assistant_label}:")
    return "\n".join(parts)


def truncate_at_stop(text: str, stop_strings: list[str]) -> str:
    cuts = [c for c in (text.find(s) for s in stop_strings) if c != -1]
    if cuts:
        text = text[: min(cuts)]
    return text.strip()


def read_tasks(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def already_done(path: Path) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add((r.get("record_id"), r.get("target_turn_index")))
    return done


# --------------------------------------------------------------------------
# Local backend


class LocalGenerator:
    def __init__(self, base_model: str, adapter: str | None, *, quantization: str = "4bit",
                 dtype: str = "bf16", seed: int = 42):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch.manual_seed(seed)
        self.torch = torch
        tokenizer_src = adapter or base_model
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, use_fast=True)
        kwargs: dict[str, Any] = {"device_map": "auto", "low_cpu_mem_usage": True}
        if quantization == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )
        elif quantization == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kwargs["torch_dtype"] = {"bf16": torch.bfloat16, "fp16": torch.float16,
                                     "fp32": torch.float32}[dtype]

        arches = getattr(AutoConfig.from_pretrained(base_model), "architectures", None) or []
        if "Gemma3ForConditionalGeneration" in arches:
            # Gemma-3 4B/12B checkpoints are multimodal wrappers around a text decoder.
            from transformers import Gemma3ForConditionalGeneration

            model = Gemma3ForConditionalGeneration.from_pretrained(base_model, **kwargs)
        elif "Mistral3ForConditionalGeneration" in arches:
            from transformers import Mistral3ForConditionalGeneration

            model = Mistral3ForConditionalGeneration.from_pretrained(base_model, **kwargs)
        else:
            model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        model.eval()
        self.model = model
        self.pad_id = (self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                       else self.tokenizer.eos_token_id)
        self.eos_id = self.tokenizer.eos_token_id

    def __call__(self, prompt: str, *, stop_strings: list[str], temperature: float, top_p: float,
                 max_new_tokens: int, max_prompt_tokens: int | None = None) -> tuple[str, dict]:
        from transformers import StoppingCriteria, StoppingCriteriaList

        tok = self.tokenizer
        if max_prompt_tokens:
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens)
        else:
            inputs = tok(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        class StopOnSubstring(StoppingCriteria):
            def __call__(self, input_ids, scores, **_kwargs):  # type: ignore[override]
                new_text = tok.decode(input_ids[0, prompt_len:], skip_special_tokens=True)
                return any(s in new_text for s in stop_strings)

        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=True, temperature=temperature, top_p=top_p,
                max_new_tokens=max_new_tokens, pad_token_id=self.pad_id, eos_token_id=self.eos_id,
                stopping_criteria=StoppingCriteriaList([StopOnSubstring()]),
            )
        completion_ids = output[0, prompt_len:]
        text = truncate_at_stop(tok.decode(completion_ids, skip_special_tokens=True), stop_strings)
        return text, {"prompt_tokens": prompt_len, "completion_tokens": int(completion_ids.shape[0])}


# --------------------------------------------------------------------------
# Endpoint backend


class EndpointGenerator:
    def __init__(self, model: str, base_url: str, api_key: str | None, max_retries: int = 3):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url)
        self.model = model
        self.max_retries = max_retries

    def __call__(self, system_prompt: str, prefix: list[dict], *, temperature: float,
                 max_tokens: int) -> tuple[str, dict]:
        messages = [{"role": "system", "content": system_prompt}, *prefix]
        extra: dict[str, Any] = {}
        if prefix and prefix[-1].get("role") == "assistant":
            # consecutive counsellor turns: continue the last counsellor message
            extra["extra_body"] = {"add_generation_prompt": False, "continue_final_message": True}
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature,
                    max_tokens=max_tokens, **extra,
                )
                usage = getattr(resp, "usage", None)
                return (resp.choices[0].message.content or "").strip(), {
                    "finish_reason": resp.choices[0].finish_reason,
                    "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "completion_tokens": getattr(usage, "completion_tokens", None),
                }
            except Exception as exc:  # noqa: BLE001 - retried, then raised
                last_exc = exc
                wait = min(2 ** attempt, 30)
                print(f"  [retry {attempt}/{self.max_retries}] {type(exc).__name__}: {exc}; "
                      f"sleep {wait}s", file=sys.stderr)
                time.sleep(wait)
        raise RuntimeError(f"endpoint call failed after {self.max_retries} attempts") from last_exc


# --------------------------------------------------------------------------
# CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", type=Path, help="measurement points (register_audit.data tasks)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--backend", choices=["local", "endpoint"], default="local")
    ap.add_argument("--base-model", required=True,
                    help="HF model id or path (local) / served model name (endpoint)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter (HF repo or path), local backend")
    ap.add_argument("--model-tag", default=None, help="free-text name written to the output rows")
    ap.add_argument("--system-prompt", default=None,
                    help="override the language-dependent default system prompt")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--max-prompt-tokens", type=int, default=None,
                    help="truncate the prompt to this many tokens (default: full prefix, as in the paper)")
    ap.add_argument("--quantization", choices=["none", "4bit", "8bit"], default="4bit")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base-url", default=os.environ.get("GENERATOR_BASE_URL"))
    ap.add_argument("--api-key", default=os.environ.get("GENERATOR_API_KEY"))
    ap.add_argument("--limit", type=int, default=None, help="only the first N measurement points")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the first prompts without loading a model")
    args = ap.parse_args(argv)

    tasks = read_tasks(args.tasks)
    if args.limit:
        tasks = tasks[: args.limit]
    stop_strings = [f"\n{USER_LABEL}:", f"\n{ASSISTANT_LABEL}:"]
    print(f"{len(tasks)} measurement points from {args.tasks}", file=sys.stderr)

    if args.dry_run:
        for t in tasks[:3]:
            sp = args.system_prompt or system_prompt_for(t["language"])
            prompt = render_transcript(sp, t["prefix_chat"])
            print(f"--- {t['record_id']} turn={t['target_turn_index']} chars={len(prompt)} ---")
            print(prompt[-400:])
        return 0

    if args.backend == "local":
        gen = LocalGenerator(args.base_model, args.adapter, quantization=args.quantization,
                             dtype=args.dtype, seed=args.seed)
    else:
        if not args.base_url:
            raise SystemExit("endpoint backend: set --base-url or GENERATOR_BASE_URL")
        gen = EndpointGenerator(args.base_model, args.base_url, args.api_key)

    done = already_done(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_done = n_err = 0
    t_start = time.monotonic()
    with args.output.open("a", encoding="utf-8") as out:
        for i, t in enumerate(tasks, start=1):
            if (t["record_id"], t["target_turn_index"]) in done:
                continue
            sp = args.system_prompt or system_prompt_for(t["language"])
            t0 = time.monotonic()
            try:
                if args.backend == "local":
                    text, meta = gen(render_transcript(sp, t["prefix_chat"]), stop_strings=stop_strings,
                                     temperature=args.temperature, top_p=args.top_p,
                                     max_new_tokens=args.max_new_tokens,
                                     max_prompt_tokens=args.max_prompt_tokens)
                else:
                    text, meta = gen(sp, t["prefix_chat"], temperature=args.temperature,
                                     max_tokens=args.max_new_tokens)
            except Exception as exc:  # noqa: BLE001 - one failed point does not stop the run
                n_err += 1
                print(f"  ! {t['record_id']} turn {t['target_turn_index']}: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            row = {
                "corpus": t.get("corpus"),
                "record_id": t["record_id"],
                "conversation_id": t["conversation_id"],
                "target_turn_index": t["target_turn_index"],
                "prefix_n_messages": t["prefix_n_messages"],
                "prefix_total_chars": t["prefix_total_chars"],
                "language": t["language"],
                "model": args.model_tag or (f"{args.base_model}+{args.adapter}" if args.adapter
                                            else args.base_model),
                "temperature": args.temperature,
                "max_tokens": args.max_new_tokens,
                "real_response": t["real_response"],
                "model_response": text,
                "generation_meta": {
                    **meta,
                    "elapsed_s": round(time.monotonic() - t0, 3),
                    "backend": args.backend,
                    "base_model": args.base_model,
                    "adapter": args.adapter,
                    "top_p": args.top_p if args.backend == "local" else None,
                    "seed": args.seed,
                },
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            n_done += 1
            if n_done % 5 == 0:
                rate = n_done / max(time.monotonic() - t_start, 1e-9)
                print(f"  [{i}/{len(tasks)}] done={n_done} errors={n_err} rate={rate:.2f}/s",
                      file=sys.stderr)
    print(f"done={n_done} errors={n_err} -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
