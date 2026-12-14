"""Compare the base Qwen model with a saved LoRA adapter on the test set.

Run from the project root with:

    uv run modal run src/evaluate_lora.py

By default, this evaluates the adapter saved in
``/artifacts/qwen3-4b-instruct-2507-20261212-071153/adapter``. To choose a
different run, pass its path printed by the training script, for example:

    uv run modal run src/evaluate_lora.py --adapter-path /artifacts/qwen3-4b-instruct-2507-RUN_ID/adapter
"""

from __future__ import annotations

import ast
import csv
import gc
import json
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DATASET_PATH = PROJECT_ROOT / "synthetic_test_data.csv"
REMOTE_TEST_DATASET_PATH = "/root/synthetic_test_data.csv"

MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
MAX_SEQ_LENGTH = 2048
GENERATION_BATCH_SIZE = 2
MAX_NEW_TOKENS = 192
DEFAULT_ADAPTER_PATH = "/artifacts/qwen3-4b-instruct-2507-20261213-043844/adapter"

SYSTEM_PROMPT = """You are a financial-advising assistant. Answer using the supplied context.
Do not invent client-specific facts. If the context says No Records Found,
explain that no matching client record was found and ask for information that
would help answer the question. Distinguish general guidance from facts about
a client. Respond only in English. Do not emit tool calls, tool-call markers,
or other control tokens; answer in plain text."""

app = modal.App("financial-advising-lora-evaluation")

# Keep the evaluation environment consistent with training and put the local
# test CSV into the image only after all other image build steps.
evaluation_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .uv_pip_install(
        "peft",
        "rouge-score==0.1.2",
        "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git",
        "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git",
    )
    .env({"HF_HOME": "/model-cache"})
    .add_local_file(TEST_DATASET_PATH, REMOTE_TEST_DATASET_PATH)
)

model_cache_volume = modal.Volume.from_name(
    "financial-advising-lora-model-cache", create_if_missing=True
)
artifacts_volume = modal.Volume.from_name(
    "financial-advising-lora-artifacts", create_if_missing=True
)


def _parse_contexts(raw_contexts: str) -> list[str]:
    # Support both standard JSON and older Ragas CSV rows containing Python
    # literal list representations.
    try:
        contexts = json.loads(raw_contexts)
    except json.JSONDecodeError:
        contexts = ast.literal_eval(raw_contexts)

    if isinstance(contexts, str):
        contexts = [contexts]
    if not isinstance(contexts, list):
        raise ValueError(f"Expected a context list, received {type(contexts).__name__}")

    return [
        context if isinstance(context, str) else json.dumps(context, ensure_ascii=False)
        for context in contexts
    ]


def _messages_for_row(row: dict[str, str]) -> list[dict[str, str]]:
    # Use the same system/user structure as training, with all source contexts
    # combined into one prompt section.
    contexts = _parse_contexts(row["reference_contexts"])
    context_text = "\n\n---\n\n".join(contexts) if contexts else "No Records Found"
    user_content = (
        f"Context:\n{context_text}\n\n"
        f"Question:\n{row['user_input'].strip()}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _read_test_rows() -> list[dict[str, str]]:
    with open(REMOTE_TEST_DATASET_PATH, newline="", encoding="utf-8-sig") as csv_file:
        rows = list(csv.DictReader(csv_file))

    required_columns = {"user_input", "reference_contexts", "reference"}
    if not rows or not required_columns.issubset(rows[0]):
        raise ValueError(
            f"{REMOTE_TEST_DATASET_PATH} must contain columns {sorted(required_columns)}"
        )
    return rows


def _find_latest_adapter() -> Path:
    # Directory names include sortable UTC timestamps, so the last match is
    # the most recently saved run when no explicit path was supplied.
    adapter_configs = sorted(
        Path("/artifacts").glob(
            "qwen3-4b-instruct-2507-*/adapter/adapter_config.json"
        )
    )
    if not adapter_configs:
        raise FileNotFoundError(
            "No saved adapter found in /artifacts. Run src/finetune.py first, "
            "or pass --adapter-path to a saved adapter."
        )
    return adapter_configs[-1].parent


def _calculate_rouge(model, tokenizer, rows, torch):
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    first_examples = []
    device = next(model.parameters()).device
    old_padding_side = tokenizer.padding_side
    old_use_cache = model.config.use_cache
    tokenizer.padding_side = "left"
    model.config.use_cache = True
    model.eval()

    try:
        # Generate in small batches to fit the T4, then compare each completion
        # against its reference with the same three ROUGE F1 measures.
        for start in range(0, len(rows), GENERATION_BATCH_SIZE):
            batch_rows = rows[start : start + GENERATION_BATCH_SIZE]
            prompts = [
                tokenizer.apply_chat_template(
                    _messages_for_row(row),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row in batch_rows
            ]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
            ).to(device)

            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    # The model config has a large max_length. Setting a
                    # total limit here avoids also setting max_new_tokens.
                    max_length=encoded["input_ids"].shape[1] + MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            prompt_length = encoded["input_ids"].shape[1]
            predictions = tokenizer.batch_decode(
                generated[:, prompt_length:], skip_special_tokens=True
            )
            for offset, (prediction, row) in enumerate(zip(predictions, batch_rows)):
                scores = scorer.score(row["reference"].strip(), prediction.strip())
                for name in totals:
                    totals[name] += scores[name].fmeasure
                example_index = start + offset
                # Save only the first ten generations for human review; the
                # full test set still contributes to the metric averages.
                if example_index < 10:
                    first_examples.append(prediction.strip())

        count = len(rows)
        mean_scores = {name: value / count for name, value in totals.items()}
        return mean_scores, first_examples
    finally:
        tokenizer.padding_side = old_padding_side
        model.config.use_cache = old_use_cache


@app.function(
    image=evaluation_image,
    gpu="T4",
    timeout=4 * 60 * 60,
    volumes={
        "/model-cache": model_cache_volume,
        "/artifacts": artifacts_volume,
    },
)
def evaluate(adapter_path: str = "") -> dict:
    # Import Unsloth first so its patches are applied before model loading.
    import unsloth  # noqa: F401

    import torch
    from peft import PeftModel
    from unsloth import FastLanguageModel

    # Validate data and adapter before spending time loading either model.
    rows = _read_test_rows()
    selected_adapter = Path(adapter_path) if adapter_path else _find_latest_adapter()
    if not (selected_adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"No adapter_config.json found in adapter directory {selected_adapter}"
        )

    print(f"Test examples: {len(rows)}")
    print(f"LoRA adapter: {selected_adapter}")

    # Score the unmodified base model first, then free its GPU memory before
    # loading the adapter-equipped copy for a fair same-data comparison.
    base_model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.float16,
        load_in_4bit=True,
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    FastLanguageModel.for_inference(base_model)
    print("Evaluating base model...")
    base_scores, base_first_examples = _calculate_rouge(
        base_model, tokenizer, rows, torch
    )
    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    adapted_base, adapted_tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.float16,
        load_in_4bit=True,
    )
    adapted_model = PeftModel.from_pretrained(adapted_base, str(selected_adapter))
    adapted_tokenizer.pad_token = adapted_tokenizer.pad_token or adapted_tokenizer.eos_token
    FastLanguageModel.for_inference(adapted_model)
    print("Evaluating LoRA-adapted model...")
    adapted_scores, lora_first_examples = _calculate_rouge(
        adapted_model, adapted_tokenizer, rows, torch
    )

    results = {"base": base_scores, "lora": adapted_scores}
    print("\nMean ROUGE F1 on the test set (higher indicates more reference overlap):")
    print(f"{'Metric':<12}{'Base':>10}{'LoRA':>10}{'Change':>10}")
    for key in ("rouge1", "rouge2", "rougeL"):
        base = base_scores[key]
        lora = adapted_scores[key]
        print(f"{key:<12}{base:>10.4f}{lora:>10.4f}{lora - base:>+10.4f}")
    examples = [
        {
            "test_index": index + 1,
            "user_input": rows[index]["user_input"],
            "reference": rows[index]["reference"],
            "base_output": base_first_examples[index],
            "lora_output": lora_first_examples[index],
        }
        for index in range(min(10, len(rows)))
    ]
    return {"scores": results, "examples": examples}


@app.local_entrypoint()
def main(adapter_path: str = DEFAULT_ADAPTER_PATH) -> None:
    from csv import DictWriter

    # Run evaluation on Modal, then save the qualitative sample comparison
    # locally where it can be reviewed alongside the CSV datasets.
    evaluation = evaluate.remote(adapter_path)
    output_path = PROJECT_ROOT / "test_model_comparison_first10.csv"
    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = DictWriter(
            csv_file, fieldnames=list(evaluation["examples"][0].keys())
        )
        writer.writeheader()
        writer.writerows(evaluation["examples"])

    print(f"Evaluation complete: {evaluation['scores']}")
    print(f"First 10 side-by-side generations saved to {output_path}")
