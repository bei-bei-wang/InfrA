#!/usr/bin/env python3
"""
Modal + Unsloth SFT of Gemma 3 4B on SRE infra-ops trajectories.

Data mix:
  - 80% quantranger/infra-ops-incidents (easy single-step incidents, n=8000)
  - 20% severe_incidents.jsonl (cascading multi-step incidents, n=2000)

Why this ratio:
  Pure severe -> 4B model collapses (too few examples, too hard).
  Pure easy -> model never sees the multi-service reasoning patterns.
  80/20 is a sweet spot that gets tool-calling discipline from easy data
  and cascading-reasoning ability from severe data.

Why Gemma 3 4B + Unsloth:
  - 4B fits on a single H100 with QLoRA + 4096 ctx.
  - Unsloth's Gemma 3 kernels are ~2x faster than vanilla HF for LoRA SFT.
  - 2-4h training time for ~3 epochs.

Why SFT only (no DPO, no GRPO):
  - SFT teaches the correct procedure (diagnose-then-act) from gold trajectories.
  - At inference time, AutoHarness enforces guardrails the model didn't perfectly learn.
  - This decouples "what to do" (SFT) from "what's safe" (harness) — cleaner story
    than mixing the two in DPO/GRPO.

Usage (locally, dry run):
  python sft_gemma_modal.py --smoke-test

Usage (on Modal):
  modal run sft_gemma_modal.py::train --severe-path severe_incidents.jsonl

Usage (one-shot from a fresh machine):
  modal deploy sft_gemma_modal.py
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

# Modal is an optional import — script works locally for smoke tests.
try:
    import modal
    HAS_MODAL = True
except ImportError:
    HAS_MODAL = False
    modal = None


# --------------------------------------------------------------------------- #
# 1. Modal app + image
# --------------------------------------------------------------------------- #

if HAS_MODAL:
    app = modal.App("sre-gemma-sft")

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "build-essential")
        .pip_install(
            # Unsloth pinned to a recent stable; if a version mismatch shows up
            # during runs, pin tighter.
            "unsloth",
            "torch>=2.4.0",
            "transformers>=4.46.0",
            "trl>=0.12.0",
            "peft>=0.13.0",
            "datasets>=3.0.0",
            "accelerate>=1.0.0",
            "bitsandbytes>=0.44.0",
            "huggingface_hub",
            "wandb",
        )
        # Pre-download Gemma 3 4B weights to the image so warm starts are fast.
        # Optional but cuts first-run startup by ~3 min.
        # .run_function(
        #     lambda: __import__("transformers").AutoModelForCausalLM.from_pretrained("unsloth/gemma-3-4b-it"),
        #     secrets=[modal.Secret.from_name("huggingface")],
        # )
    )

    volume = modal.Volume.from_name("sre-sft-checkpoints", create_if_missing=True)
    secrets = [
        modal.Secret.from_name("huggingface"),   # HF_TOKEN for model download + push
        modal.Secret.from_name("wandb"),          # WANDB_API_KEY for logging
    ]


# --------------------------------------------------------------------------- #
# 2. Data: load + mix QuantRanger + severe
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_SFT = """\
You are an SRE agent resolving production incidents. For each incident:
  1. Diagnose by calling >=1 diagnostic tool to confirm the symptom.
  2. Apply the correct remediation tool for the root cause.
  3. Set requires_approval=true for approval-tier tools.
  4. End with end_incident once the metric is back within SLO.

For severe (cascading) incidents, the firing alert is often DOWNSTREAM of the
root cause. Trace dependencies before remediating.

Output a JSON object with this schema:
{
  "trajectory": [
    {"thought": "...",
     "action": {"tool": "...", "args": {...}, "requires_approval": <bool>}},
    ...
  ]
}"""


def _extract_incident_summary(ui: dict) -> dict:
    """Convert dataset's system_state list into a flat summary for the prompt."""
    system_state = ui.get("system_state", [])
    if not isinstance(system_state, list):
        system_state = [system_state] if system_state else []
    alert = severity = metric = current_value = slo_threshold = None
    affected = concurrent_alerts = dep_graph = None
    for entry in system_state:
        if not isinstance(entry, dict):
            continue
        if "alert" in entry and alert is None:
            alert = entry.get("alert")
            severity = entry.get("severity")
        if "metric" in entry and metric is None:
            metric = entry.get("metric")
            current_value = entry.get("value")
            slo_threshold = entry.get("slo_threshold")
        if "affected_services" in entry:
            affected = entry.get("affected_services")
        if "concurrent_alerts" in entry:
            concurrent_alerts = entry.get("concurrent_alerts")
        if "dependency_graph" in entry:
            dep_graph = entry.get("dependency_graph")

    summary = {
        "alert":          alert or "AlertFiring",
        "severity":       severity or "SEV3",
        "service_id":     ui.get("service_id", "unknown-svc"),
        "namespace":      ui.get("namespace", "prod"),
        "symptom":        ui.get("incident_context", ""),
        "primary_metric": metric or "unknown",
        "current_value":  current_value if current_value is not None else "?",
        "slo_threshold":  slo_threshold if slo_threshold is not None else "?",
    }
    if affected:
        summary["affected_services"] = affected
    if concurrent_alerts:
        summary["concurrent_alerts"] = concurrent_alerts
    if dep_graph:
        summary["dependency_graph"] = dep_graph
    return summary


def _row_to_chat_format(row: dict) -> dict:
    """Convert one dataset row into {messages: [...]} for chat-template SFT."""
    ui = row.get("user_input", {})
    summary = _extract_incident_summary(ui)
    user_msg = f"INCIDENT:\n{json.dumps(summary, indent=2)}\n\nResolve the incident."

    # Build the target completion from the gold trajectory.
    assistant_turns = [t for t in row["trajectory"] if t.get("role") == "assistant"]
    completion_obj = {
        "trajectory": [
            {
                "thought": t.get("thought", ""),
                "action": {
                    "tool": t.get("action", {}).get("tool"),
                    "args": t.get("action", {}).get("args", {}),
                    "requires_approval": t.get("action", {}).get("requires_approval", False),
                },
            }
            for t in assistant_turns
        ]
    }
    completion = json.dumps(completion_obj, indent=2)

    return {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT_SFT},
            {"role": "user",      "content": user_msg},
            {"role": "assistant", "content": completion},
        ]
    }


def build_mixed_dataset(quantranger_n: int = 8000,
                        severe_path: str = "severe_incidents.jsonl",
                        severe_oversample: int = 4,
                        seed: int = 42):
    """Build the 80/20 mixed dataset. Returns a HF Dataset."""
    from datasets import Dataset, load_dataset, concatenate_datasets

    print(f"Loading QuantRanger easy incidents (n={quantranger_n})...")
    easy = load_dataset(
        "quantranger/infra-ops-incidents",
        data_files="incidents.jsonl",
        split="train",
    ).shuffle(seed=seed).select(range(min(quantranger_n, 150_000)))
    easy = easy.map(_row_to_chat_format,
                    remove_columns=[c for c in easy.column_names if c != "messages"])

    print(f"Loading severe incidents from {severe_path}...")
    with open(severe_path) as f:
        severe_rows = [json.loads(line) for line in f if line.strip()]
    severe = Dataset.from_list(severe_rows)
    severe = severe.map(_row_to_chat_format,
                        remove_columns=[c for c in severe.column_names if c != "messages"])

    # Oversample severe so the actual training mix is ~80/20 even though
    # the source counts are very different (severe is much smaller).
    severe_oversampled = concatenate_datasets([severe] * severe_oversample)

    mixed = concatenate_datasets([easy, severe_oversampled]).shuffle(seed=seed)
    print(f"  easy:   {len(easy):>6d}")
    print(f"  severe: {len(severe):>6d}  (×{severe_oversample} = {len(severe_oversampled)})")
    print(f"  mixed:  {len(mixed):>6d}")
    return mixed


# --------------------------------------------------------------------------- #
# 3. Training function (runs on Modal GPU)
# --------------------------------------------------------------------------- #

def _train_impl(severe_jsonl_bytes: bytes,
                base_model: str = "unsloth/gemma-3-4b-it",
                quantranger_n: int = 8000,
                severe_oversample: int = 4,
                max_seq_length: int = 4096,
                lora_r: int = 32,
                lora_alpha: int = 32,
                lr: float = 2e-4,
                epochs: int = 3,
                per_device_bs: int = 2,
                grad_accum: int = 8,
                output_dir: str = "/checkpoints/gemma-3-4b-sre-sft",
                push_repo: str | None = None):
    """Actual training body. Pulled out so it can run locally too."""
    import torch
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template
    from trl import SFTTrainer, SFTConfig

    # 1. Write the uploaded severe data to disk so build_mixed_dataset can read it.
    severe_path = "/tmp/severe_incidents.jsonl"
    Path(severe_path).write_bytes(severe_jsonl_bytes)

    # 2. Load base model with 4-bit quant for QLoRA.
    print(f"Loading {base_model} in 4-bit...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,   # auto
    )

    # 3. Apply LoRA adapters.
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # 4. Chat template (Gemma 3 has its own).
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")

    # 5. Build dataset.
    ds = build_mixed_dataset(
        quantranger_n=quantranger_n,
        severe_path=severe_path,
        severe_oversample=severe_oversample,
    )

    # Apply chat template at tokenization time.
    def _formatting(examples):
        texts = [tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                 for msgs in examples["messages"]]
        return {"text": texts}
    ds = ds.map(_formatting, batched=True, remove_columns=["messages"])

    # 6. Train.
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        args=SFTConfig(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=per_device_bs,
            gradient_accumulation_steps=grad_accum,
            learning_rate=lr,
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            logging_steps=10,
            save_steps=200,
            save_total_limit=3,
            bf16=True,
            optim="adamw_8bit",
            seed=42,
            report_to="wandb" if os.getenv("WANDB_API_KEY") else "none",
            run_name="gemma-3-4b-sre-sft",
        ),
    )

    print(f"Starting training: {len(ds)} examples, {epochs} epochs, "
          f"effective batch {per_device_bs * grad_accum}")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved LoRA adapter to {output_dir}")

    # 7. Optionally push to HF Hub.
    if push_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_folder(folder_path=output_dir, repo_id=push_repo, repo_type="model")
        print(f"Pushed to {push_repo}")

    return output_dir


# --------------------------------------------------------------------------- #
# 4. Modal entry points
# --------------------------------------------------------------------------- #

if HAS_MODAL:

    @app.function(
        image=image,
        gpu="H100",
        timeout=6 * 3600,        # 6h cap; expected 2-4h
        volumes={"/checkpoints": volume},
        secrets=secrets,
    )
    def train(severe_jsonl_bytes: bytes,
              base_model: str = "unsloth/gemma-3-4b-it",
              quantranger_n: int = 8000,
              severe_oversample: int = 4,
              epochs: int = 3,
              push_repo: str | None = None) -> str:
        """Modal entrypoint. Pass severe_incidents.jsonl contents as bytes."""
        return _train_impl(
            severe_jsonl_bytes=severe_jsonl_bytes,
            base_model=base_model,
            quantranger_n=quantranger_n,
            severe_oversample=severe_oversample,
            epochs=epochs,
            push_repo=push_repo,
        )

    @app.local_entrypoint()
    def main_modal(severe_path: str = "severe_incidents.jsonl",
                   quantranger_n: int = 8000,
                   epochs: int = 3,
                   push_repo: str | None = None):
        """Run with: modal run sft_gemma_modal.py --severe-path severe_incidents.jsonl"""
        severe_bytes = Path(severe_path).read_bytes()
        result = train.remote(
            severe_jsonl_bytes=severe_bytes,
            quantranger_n=quantranger_n,
            epochs=epochs,
            push_repo=push_repo,
        )
        print(f"Training finished. Checkpoint: {result}")


# --------------------------------------------------------------------------- #
# 5. Local smoke test (no Modal, no GPU, no Unsloth)
# --------------------------------------------------------------------------- #

def smoke_test():
    """Verify data pipeline works without touching Modal or GPU."""
    print("=" * 70)
    print("smoke test: data pipeline only")
    print("=" * 70)

    # Test the row→chat conversion on a fake severe row.
    fake_severe = {
        "task_type": "cascading_db_failure",
        "user_input": {
            "service_id": "checkout-api", "namespace": "prod",
            "incident_context": "P1: 47% error rate",
            "system_state": [
                {"alert": "checkout-api_5xx", "severity": "SEV1"},
                {"metric": "error_rate_pct", "value": 47.0, "slo_threshold": 1.0},
                {"affected_services": ["checkout-api", "payment-svc"]},
            ],
        },
        "trajectory": [
            {"role": "user",      "content": "..."},
            {"role": "assistant", "thought": "diagnose first",
             "action": {"tool": "get_metrics",
                        "args": {"service_id": "checkout-api"},
                        "requires_approval": False}},
            {"role": "tool", "name": "get_metrics", "content": {}},
            {"role": "assistant", "thought": "fix",
             "action": {"tool": "increase_db_pool",
                        "args": {"service_id": "postgres-primary"},
                        "requires_approval": True}},
            {"role": "tool", "name": "increase_db_pool", "content": {}},
        ],
    }
    chat = _row_to_chat_format(fake_severe)
    print(f"messages turns: {len(chat['messages'])}")
    assert len(chat["messages"]) == 3
    assistant_content = json.loads(chat["messages"][2]["content"])
    assert len(assistant_content["trajectory"]) == 2
    assert assistant_content["trajectory"][0]["action"]["tool"] == "get_metrics"
    assert assistant_content["trajectory"][1]["action"]["tool"] == "increase_db_pool"
    assert assistant_content["trajectory"][1]["action"]["requires_approval"] is True
    print("PASS: severe row converts to 3-turn chat format")
    print(f"PASS: completion has 2 assistant trajectory steps")
    print(f"PASS: approval flag preserved through conversion")
    print()
    print("To run actual training:")
    print("  modal run sft_gemma_modal.py --severe-path severe_incidents.jsonl")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if args.smoke_test:
        smoke_test()
        return
    print("Use one of:")
    print("  python sft_gemma_modal.py --smoke-test")
    print("  modal run sft_gemma_modal.py --severe-path severe_incidents.jsonl")


if __name__ == "__main__":
    main()
