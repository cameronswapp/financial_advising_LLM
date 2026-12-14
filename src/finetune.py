"""Fine-tune Qwen3-4B-Instruct-2507 with Unsloth on Modal.

Run from the project root with:

    uv run modal run src/finetune.py

The first 400 rows of ``synthetic_dataset.csv`` are used for training. The
remaining rows are held out for validation. The separate synthetic test set is
not read by this script.
"""

from __future__ import annotations

import ast
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import modal


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "synthetic_dataset.csv"
REMOTE_DATASET_PATH = "/root/synthetic_dataset.csv"

MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
TRAIN_EXAMPLES = 400
NUM_TRAIN_EPOCHS = 3
MAX_SEQ_LENGTH = 2048

PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 8
LEARNING_RATE = 1e-4
LORA_RANK = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
WARMUP_RATIO = 0.05
WEIGHT_DECAY = 0.01
SEED = 42

ROUGE_GENERATION_BATCH_SIZE = 2
ROUGE_MAX_NEW_TOKENS = 192

# The loaded tokenizer template inserts this empty block before completed
# assistant messages. Instruct-2507 inference prompts end at the assistant
# header, so remove the block from supervised transcripts to make the
# assistant target start with the answer itself.
EMPTY_THINK_BLOCK = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
ASSISTANT_HEADER = "<|im_start|>assistant\n"

SYSTEM_PROMPT = """You are a financial-advising assistant. Answer using the supplied context.
Do not invent client-specific facts. If the context says No Records Found,
explain that no matching client record was found and ask for information that
would help answer the question. Distinguish general guidance from facts about
a client. Respond only in English. Do not emit tool calls, tool-call markers,
or other control tokens; answer in plain text."""


def _render_training_conversation(tokenizer, messages: list[dict[str, str]]) -> str:
    """Render a transcript and omit the template's empty thinking prefill."""
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    count = rendered.count(EMPTY_THINK_BLOCK)
    if count != 1:
        raise ValueError(
            "Expected exactly one empty Qwen think block in a completed "
            f"assistant transcript, found {count}. Inspect tokenizer.chat_template."
        )
    return rendered.replace(EMPTY_THINK_BLOCK, ASSISTANT_HEADER, 1)

app = modal.App("financial-advising-lora-finetune")

# Keep the training environment isolated from the local project dependencies.
# Install the current Unsloth sources: the older 2025.7.x pins did not
# recognize Qwen3-4B-Instruct-2507. The Git dependencies follow the update
# command returned by Unsloth when it reports an unsupported model.
train_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .uv_pip_install(
        "accelerate",
        "datasets",
        "peft",
        "rouge-score==0.1.2",
        "trl",
        "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git",
        "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo.git",
    )
    .env({"HF_HOME": "/model-cache"})
    .add_local_file(DATASET_PATH, REMOTE_DATASET_PATH)
)

model_cache_volume = modal.Volume.from_name(
    "financial-advising-lora-model-cache", create_if_missing=True
)
artifacts_volume = modal.Volume.from_name(
    "financial-advising-lora-artifacts", create_if_missing=True
)


def _parse_contexts(raw_contexts: str) -> list[str]:
    """Parse Ragas' CSV-serialized list of reference context strings."""
    try:
        contexts = json.loads(raw_contexts)
    except json.JSONDecodeError:
        # Some rows were emitted as Python list literals using single quotes.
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
    # Keep the prompt format consistent with inference: context and question
    # are user content, while the reference answer is the assistant target.
    contexts = _parse_contexts(row["reference_contexts"])
    context_text = "\n\n---\n\n".join(contexts) if contexts else "No Records Found"
    user_content = (
        f"Context:\n{context_text}\n\n"
        f"Question:\n{row['user_input'].strip()}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": row["reference"].strip()},
    ]


def _read_and_format_rows() -> tuple[list[str], list[dict[str, str]]]:
    # A fixed row split keeps the held-out validation portion out of training.
    with open(REMOTE_DATASET_PATH, newline="", encoding="utf-8-sig") as csv_file:
        rows = list(csv.DictReader(csv_file))

    required_columns = {"user_input", "reference_contexts", "reference"}
    if not rows or not required_columns.issubset(rows[0]):
        raise ValueError(
            f"{REMOTE_DATASET_PATH} must contain columns {sorted(required_columns)}"
        )
    if len(rows) <= TRAIN_EXAMPLES:
        raise ValueError(
            f"Expected more than {TRAIN_EXAMPLES} rows, found {len(rows)}"
        )

    train_rows = rows[:TRAIN_EXAMPLES]
    validation_rows = rows[TRAIN_EXAMPLES:]
    return [json.dumps(_messages_for_row(row), ensure_ascii=False) for row in train_rows], validation_rows


def _inspect_response_mask(trainer, tokenizer, train_conversations_json) -> None:
    """Print a few examples' masked prompt and supervised answer token spans."""
    # Include representative generic rows and, when present, a client-profile
    # row so both prompt types can be checked before a costly training run.
    sample_indices = [0, 3]
    profile_index = next(
        (
            index
            for index, conversation_json in enumerate(train_conversations_json)
            if "Client Profile"
            in json.loads(conversation_json)[1]["content"]
        ),
        None,
    )
    if profile_index is not None:
        sample_indices.append(profile_index)

    for index in dict.fromkeys(sample_indices):
        sample = trainer.train_dataset[index]
        input_ids = sample["input_ids"]
        labels = sample["labels"]
        supervised_positions = [
            position
            for position, label in enumerate(labels)
            if int(label) != -100
        ]
        print(f"\n--- Response mask sample {index + 1} ---")
        print(f"Trainable tokens: {len(supervised_positions)} / {len(input_ids)}")
        if not supervised_positions:
            print("ERROR: no answer tokens are included in the loss.")
            continue

        first_supervised = supervised_positions[0]
        print(f"First trainable token position: {first_supervised}")
        print(
            "Masked prompt prefix:\n"
            + tokenizer.decode(input_ids[:first_supervised], skip_special_tokens=False)
        )
        supervised_ids = [
            token_id
            for token_id, label in zip(input_ids, labels)
            if int(label) != -100
        ]
        print(
            "Text included in loss:\n"
            + tokenizer.decode(supervised_ids, skip_special_tokens=False)
        )
        expected_answer = json.loads(train_conversations_json[index])[-1]["content"]
        print(f"Expected reference answer:\n{expected_answer}")


@app.function(
    image=train_image,
    gpu="T4",
    timeout=6 * 60 * 60,
    volumes={
        "/model-cache": model_cache_volume,
        "/artifacts": artifacts_volume,
    },
)
def finetune(check_mask_only: bool = False) -> str:
    # Import Unsloth first so its patches are applied before Transformers/TRL.
    import unsloth  # noqa: F401

    import torch
    from datasets import Dataset
    from rouge_score import rouge_scorer
    from transformers import TrainerCallback, TrainingArguments
    from trl import SFTTrainer
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    # Prepare the split before loading the model so malformed/undersized data
    # fails quickly without allocating GPU resources.
    print(f"Loading {REMOTE_DATASET_PATH}")
    train_conversations_json, validation_rows = _read_and_format_rows()

    # Load a quantized base model and tokenizer, then attach trainable LoRA
    # weights rather than updating all base-model parameters.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.float16,
        load_in_4bit=True,
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.config.use_cache = False

    # Retain one chat-formatted text field for SFTTrainer. The response-only
    # helper below masks the system and user prompt tokens from the loss.
    train_texts = [
        _render_training_conversation(tokenizer, json.loads(conversation))
        for conversation in train_conversations_json
    ]
    validation_texts = [
        _render_training_conversation(tokenizer, _messages_for_row(row))
        for row in validation_rows
    ]
    train_dataset = Dataset.from_dict({"text": train_texts})
    validation_dataset = Dataset.from_dict({"text": validation_texts})

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules="all-linear",
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
        use_rslora=False,
    )

    # With 400 rows, batch size 2, and accumulation 8, there are about 25
    # optimizer steps per epoch. Three steps is the nearest practical cadence
    # to logging/evaluating every tenth of an epoch.
    steps_per_epoch = math.ceil(
        len(train_dataset)
        / (PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS)
    )
    log_eval_steps = max(1, round(steps_per_epoch / 10))
    print(
        f"Training rows: {len(train_dataset)}; validation rows: "
        f"{len(validation_dataset)}; optimizer steps per epoch: {steps_per_epoch}; "
        f"logging/evaluation every {log_eval_steps} steps."
    )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(f"/artifacts/qwen3-4b-instruct-2507-{run_id}")
    checkpoints_dir = run_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        num_train_epochs=NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        # Transformers 5 interprets warmup_steps values below 1 as a fraction
        # of total optimizer steps; warmup_ratio was removed in that release.
        warmup_steps=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        weight_decay=WEIGHT_DECAY,
        optim="adamw_8bit",
        fp16=True,
        bf16=False,
        logging_strategy="steps",
        logging_steps=log_eval_steps,
        eval_strategy="steps",
        eval_steps=log_eval_steps,
        save_strategy="steps",
        save_steps=log_eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
        max_grad_norm=1.0,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=False,
        args=training_args,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    # This diagnostic mode builds the exact trainer dataset and inspects which
    # tokens contribute to loss, then exits without performing optimization.
    if check_mask_only:
        _inspect_response_mask(trainer, tokenizer, train_conversations_json)
        probe_prompt = tokenizer.apply_chat_template(
            _messages_for_row(validation_rows[0])[:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        print("\nGeneration prompt ending:", repr(probe_prompt[-160:]))
        model_cache_volume.commit()
        print("Mask inspection complete; training skipped.")
        return "MASK_CHECK_ONLY"

    # ROUGE is computed separately from token-level eval loss, using greedy
    # completions from the validation rows after each epoch.
    def calculate_rouge(current_model) -> dict[str, float]:
        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        device = next(current_model.parameters()).device
        was_training = current_model.training
        old_padding_side = tokenizer.padding_side
        old_use_cache = current_model.config.use_cache
        tokenizer.padding_side = "left"
        current_model.config.use_cache = True
        current_model.eval()

        try:
            for start in range(0, len(validation_rows), ROUGE_GENERATION_BATCH_SIZE):
                batch_rows = validation_rows[start : start + ROUGE_GENERATION_BATCH_SIZE]
                prompts = [
                    tokenizer.apply_chat_template(
                        _messages_for_row(row)[:2],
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
                    generated = current_model.generate(
                        **encoded,
                        # Set a total length instead of max_new_tokens: this
                        # model's generation config has an unusually large
                        # max_length, which otherwise triggers a warning for
                        # every validation batch when both are set.
                        max_length=(
                            encoded["input_ids"].shape[1] + ROUGE_MAX_NEW_TOKENS
                        ),
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                completions = generated[:, encoded["input_ids"].shape[1] :]
                predictions = tokenizer.batch_decode(
                    completions, skip_special_tokens=True
                )
                for prediction, row in zip(predictions, batch_rows):
                    scores = scorer.score(row["reference"].strip(), prediction.strip())
                    for key in totals:
                        totals[key] += scores[key].fmeasure

            count = max(1, len(validation_rows))
            return {key: value / count for key, value in totals.items()}
        finally:
            tokenizer.padding_side = old_padding_side
            current_model.config.use_cache = old_use_cache
            if was_training:
                current_model.train()

    # Trainer callbacks expose the custom ROUGE scores in the run logs.
    class RougeAtEpochEnd(TrainerCallback):
        def __init__(self, attached_trainer):
            self.trainer = attached_trainer
            self.last_epoch = 0

        def on_epoch_end(self, args, state, control, **kwargs):
            completed_epoch = int(round(state.epoch or 0))
            if completed_epoch <= self.last_epoch:
                return control
            self.last_epoch = completed_epoch
            metrics = calculate_rouge(self.trainer.model)
            logged_metrics = {f"eval_{name}_f1": value for name, value in metrics.items()}
            self.trainer.log(logged_metrics)
            print(
                f"Validation ROUGE after epoch {completed_epoch}: "
                + ", ".join(f"{name}={value:.4f}" for name, value in metrics.items())
            )
            return control

    trainer.add_callback(RougeAtEpochEnd(trainer))
    # Fit the LoRA, save the selected adapter/tokenizer, and commit the Modal
    # volume so the evaluator and chat app can load the saved files.
    trainer.train()

    adapter_path = run_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    model_cache_volume.commit()
    artifacts_volume.commit()

    print(f"Saved LoRA adapter and tokenizer to {adapter_path}")
    return str(adapter_path)


@app.local_entrypoint()
def main(check_mask_only: bool = False) -> None:
    function_call = finetune.spawn(check_mask_only=check_mask_only)
    print(f"Started Modal training call: {function_call.object_id}")
    result = function_call.get()
    if check_mask_only:
        print("Response-mask inspection finished; no training was run.")
    else:
        print(f"Training finished. Adapter saved in Modal Volume at {result}")
