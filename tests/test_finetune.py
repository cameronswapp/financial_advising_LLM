import csv
import json
import sys
import types

import pytest

from src import finetune


def row(index=1, context='["No Records Found"]'):
    return {
        "user_input": f"question {index}",
        "reference_contexts": context,
        "reference": f"answer {index}",
    }


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('["one", "two"]', ["one", "two"]),
        ("['one', 'two']", ["one", "two"]),
        ('"one"', ["one"]),
        ('[{"x": 1}]', ['{"x": 1}']),
    ],
)
def test_context_parser(raw, expected):
    assert finetune._parse_contexts(raw) == expected


def test_context_parser_rejects_non_list_values():
    with pytest.raises(ValueError, match="Expected a context list"):
        finetune._parse_contexts("42")


def test_messages_and_rows_split_training_and_validation(tmp_path, monkeypatch):
    assert finetune._messages_for_row(row())[1]["content"].endswith("question 1")
    data_path = tmp_path / "dataset.csv"
    with data_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["user_input", "reference_contexts", "reference"])
        writer.writeheader()
        writer.writerows([row(i) for i in range(1, 4)])
    monkeypatch.setattr(finetune, "REMOTE_DATASET_PATH", str(data_path))
    monkeypatch.setattr(finetune, "TRAIN_EXAMPLES", 2)

    conversations, validation = finetune._read_and_format_rows()
    assert len(conversations) == 2
    assert json.loads(conversations[0])[-1]["content"] == "answer 1"
    assert validation == [row(3)]


def test_read_rows_validates_columns_and_split_size(tmp_path, monkeypatch):
    path = tmp_path / "bad.csv"
    path.write_text("question,answer\nq,a\n", encoding="utf-8")
    monkeypatch.setattr(finetune, "REMOTE_DATASET_PATH", str(path))
    with pytest.raises(ValueError, match="must contain columns"):
        finetune._read_and_format_rows()
    path.write_text("user_input,reference_contexts,reference\nq,[],a\n", encoding="utf-8")
    monkeypatch.setattr(finetune, "TRAIN_EXAMPLES", 1)
    with pytest.raises(ValueError, match="Expected more than"):
        finetune._read_and_format_rows()


def test_render_training_transcript_removes_exact_empty_think_block():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "prompt<|im_start|>assistant\n<think>\n\n</think>\n\nanswer<|im_end|>"

    rendered = finetune._render_training_conversation(Tokenizer(), [{"role": "assistant", "content": "answer"}])
    assert rendered == "prompt<|im_start|>assistant\nanswer<|im_end|>"


def test_render_training_transcript_rejects_unexpected_template():
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "<|im_start|>assistant\nanswer"

    with pytest.raises(ValueError, match="found 0"):
        finetune._render_training_conversation(Tokenizer(), [])


def test_inspect_response_mask_prints_decoded_prompt_and_answer(capsys):
    conversation = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Client Profile\n{}"},
        {"role": "assistant", "content": "response"},
    ]

    class Tokenizer:
        def decode(self, token_ids, skip_special_tokens=False):
            return "tokens:" + ",".join(map(str, token_ids))

    trainer = type(
        "Trainer",
        (),
        {
            "train_dataset": [
                {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]}
                for _ in range(4)
            ]
        },
    )()
    conversations = [json.dumps(conversation) for _ in range(4)]
    finetune._inspect_response_mask(trainer, Tokenizer(), conversations)
    output = capsys.readouterr().out
    assert "Trainable tokens: 2 / 3" in output
    assert "Expected reference answer:\nresponse" in output


def test_finetune_mask_only_path_builds_datasets_without_training(tmp_path, monkeypatch, capsys):
    train_messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "a question"},
        {"role": "assistant", "content": "an answer"},
    ]
    conversations = [json.dumps(train_messages) for _ in range(4)]
    validation = [row(99)]

    class FakeTokenizer:
        pad_token = None
        eos_token = "eos"
        padding_side = "right"

        def apply_chat_template(self, *args, **kwargs):
            return "<|im_start|>assistant\n<think>\n\n</think>\n\nanswer<|im_end|>"

        def decode(self, ids, skip_special_tokens=False):
            return "decoded"

        def __len__(self):
            return 100

    class FakeModel:
        config = type("Config", (), {"use_cache": True})()

    tokenizer = FakeTokenizer()
    model = FakeModel()

    class FakeFastLanguageModel:
        @staticmethod
        def from_pretrained(**kwargs):
            return model, tokenizer

        @staticmethod
        def get_peft_model(candidate, **kwargs):
            return candidate

    class FakeDataset:
        @staticmethod
        def from_dict(values):
            return type("Dataset", (), {"texts": values["text"], "__len__": lambda self: len(values["text"])})()

    class FakeTrainer:
        def __init__(self, **kwargs):
            self.train_dataset = [
                {"input_ids": [1, 2], "labels": [-100, 2]} for _ in range(4)
            ]
            self.eval_dataset = kwargs["eval_dataset"]

        def train(self):
            raise AssertionError("mask-only mode must not train")

    class FakeVolume:
        def commit(self):
            pass

    unsloth_module = types.ModuleType("unsloth")
    unsloth_module.FastLanguageModel = FakeFastLanguageModel
    unsloth_chat = types.ModuleType("unsloth.chat_templates")
    unsloth_chat.train_on_responses_only = lambda trainer, **kwargs: trainer
    datasets_module = types.ModuleType("datasets")
    datasets_module.Dataset = FakeDataset
    transformers_module = types.ModuleType("transformers")
    transformers_module.TrainerCallback = object
    transformers_module.TrainingArguments = lambda **kwargs: kwargs
    trl_module = types.ModuleType("trl")
    trl_module.SFTTrainer = FakeTrainer
    torch_module = types.ModuleType("torch")
    torch_module.float16 = "float16"
    rouge_score_module = types.ModuleType("rouge_score")
    rouge_score_module.rouge_scorer = object()
    monkeypatch.setitem(sys.modules, "unsloth", unsloth_module)
    monkeypatch.setitem(sys.modules, "unsloth.chat_templates", unsloth_chat)
    monkeypatch.setitem(sys.modules, "datasets", datasets_module)
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)
    monkeypatch.setitem(sys.modules, "trl", trl_module)
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "rouge_score", rouge_score_module)
    monkeypatch.setattr(finetune, "_read_and_format_rows", lambda: (conversations, validation))
    monkeypatch.setattr(finetune, "model_cache_volume", FakeVolume())
    real_path = finetune.Path
    monkeypatch.setattr(
        finetune,
        "Path",
        lambda value: tmp_path / real_path(value).name
        if str(value).startswith("/artifacts/")
        else real_path(value),
    )

    function = list(finetune.finetune.__dict__.values())[0]._raw_f
    result = function(check_mask_only=True)

    assert result == "MASK_CHECK_ONLY"
    output = capsys.readouterr().out
    assert "Response mask sample" in output
    assert "Mask inspection complete; training skipped." in output
