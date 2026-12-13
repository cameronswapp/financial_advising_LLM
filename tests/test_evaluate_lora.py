import csv
import sys
import types

import pytest
import torch

from src import evaluate_lora as evaluator


@pytest.mark.parametrize(
    "raw, expected",
    [
        ('["one", "two"]', ["one", "two"]),
        ("['one', 'two']", ["one", "two"]),
        ('"single"', ["single"]),
        ('[{"id": 1}]', ['{"id": 1}']),
    ],
)
def test_parse_contexts(raw, expected):
    assert evaluator._parse_contexts(raw) == expected


def test_parse_contexts_rejects_other_types():
    with pytest.raises(ValueError, match="Expected a context list"):
        evaluator._parse_contexts("3")


def test_messages_for_row_formats_contexts_and_question():
    messages = evaluator._messages_for_row(
        {"reference_contexts": '["record", "advice"]', "user_input": "  How much?  "}
    )
    assert messages[0]["role"] == "system"
    assert "record\n\n---\n\nadvice" in messages[1]["content"]
    assert messages[1]["content"].endswith("Question:\nHow much?")


def test_read_test_rows_checks_required_columns(tmp_path, monkeypatch):
    path = tmp_path / "test.csv"
    path.write_text("user_input,reference_contexts,reference\nq,[],a\n", encoding="utf-8")
    monkeypatch.setattr(evaluator, "REMOTE_TEST_DATASET_PATH", str(path))
    assert evaluator._read_test_rows()[0]["user_input"] == "q"
    path.write_text("question,answer\nq,a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain columns"):
        evaluator._read_test_rows()


def test_find_latest_adapter_and_missing_adapter(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    adapter = artifacts / "qwen3-4b-instruct-2507-run" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").touch()
    original_path = evaluator.Path
    monkeypatch.setattr(evaluator, "Path", lambda path: artifacts if path == "/artifacts" else original_path(path))
    assert evaluator._find_latest_adapter() == adapter

    empty = tmp_path / "empty"
    monkeypatch.setattr(evaluator, "Path", lambda path: empty if path == "/artifacts" else original_path(path))
    with pytest.raises(FileNotFoundError, match="No saved adapter"):
        evaluator._find_latest_adapter()


def test_calculate_rouge_generates_predictions_and_restores_model_state(monkeypatch):
    class Score:
        fmeasure = 1.0

    class Scorer:
        def __init__(self, *args, **kwargs):
            pass

        def score(self, reference, prediction):
            return {name: Score() for name in ("rouge1", "rouge2", "rougeL")}

    rouge_scorer_module = types.ModuleType("rouge_score.rouge_scorer")
    rouge_scorer_module.RougeScorer = Scorer
    rouge_score_module = types.ModuleType("rouge_score")
    rouge_score_module.rouge_scorer = rouge_scorer_module
    monkeypatch.setitem(sys.modules, "rouge_score", rouge_score_module)
    monkeypatch.setitem(sys.modules, "rouge_score.rouge_scorer", rouge_scorer_module)

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        padding_side = "right"
        pad_token_id = 0
        eos_token_id = 2

        def apply_chat_template(self, messages, **kwargs):
            return "prompt:" + messages[1]["content"]

        def __call__(self, prompts, **kwargs):
            self.prompts = prompts
            return Batch(input_ids=torch.tensor([[1, 2]] * len(prompts)))

        def batch_decode(self, generated, skip_special_tokens):
            return ["a useful financial answer"] * len(generated)

    class FakeModel:
        config = type("Config", (), {"use_cache": False})()
        training = True

        def parameters(self):
            return iter([type("Parameter", (), {"device": "cpu"})()])

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def generate(self, **kwargs):
            count = len(kwargs["input_ids"])
            return torch.tensor([[1, 2, 3, 4]] * count)

    rows = [
        {"reference_contexts": '["context"]', "user_input": "question", "reference": "a useful financial answer"}
        for _ in range(3)
    ]
    tokenizer = Tokenizer()
    model = FakeModel()
    scores, examples = evaluator._calculate_rouge(model, tokenizer, rows, torch)

    assert set(scores) == {"rouge1", "rouge2", "rougeL"}
    assert all(score == pytest.approx(1.0) for score in scores.values())
    assert examples == ["a useful financial answer"] * 3
    assert tokenizer.padding_side == "right"
    assert model.config.use_cache is False
    assert model.training is False


def test_local_entrypoint_writes_first_ten_comparison_rows(tmp_path, monkeypatch, capsys):
    result = {
        "scores": {"base": {"rouge1": 0.5}, "lora": {"rouge1": 0.6}},
        "examples": [
            {"test_index": 1, "user_input": "q", "reference": "r", "base_output": "b", "lora_output": "l"}
        ],
    }
    monkeypatch.setattr(evaluator.evaluate, "remote", lambda adapter_path: result)
    monkeypatch.setattr(evaluator, "PROJECT_ROOT", tmp_path)
    evaluator.main("/adapter")
    with (tmp_path / "test_model_comparison_first10.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["lora_output"] == "l"
    assert "First 10 side-by-side generations saved" in capsys.readouterr().out


def test_evaluate_loads_base_and_adapter_and_returns_comparison(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").touch()

    class FakeModel:
        pass

    class FakeTokenizer:
        pad_token = None
        eos_token = "eos"

    model = FakeModel()
    tokenizer = FakeTokenizer()
    calls = []

    class FakeFastLanguageModel:
        @staticmethod
        def from_pretrained(**kwargs):
            return model, tokenizer

        @staticmethod
        def for_inference(candidate):
            calls.append(("inference", candidate))

    unsloth_module = types.ModuleType("unsloth")
    unsloth_module.FastLanguageModel = FakeFastLanguageModel
    peft_module = types.ModuleType("peft")

    class FakePeftModel:
        @staticmethod
        def from_pretrained(base, path):
            calls.append(("adapter", path))
            return base

    peft_module.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "unsloth", unsloth_module)
    monkeypatch.setitem(sys.modules, "peft", peft_module)
    monkeypatch.setattr(evaluator, "_read_test_rows", lambda: [{"user_input": "q", "reference": "r"}])
    metrics = iter([
        ({"rouge1": 0.4, "rouge2": 0.3, "rougeL": 0.35}, ["base answer"]),
        ({"rouge1": 0.6, "rouge2": 0.5, "rougeL": 0.55}, ["adapter answer"]),
    ])
    monkeypatch.setattr(evaluator, "_calculate_rouge", lambda *args: next(metrics))

    evaluate_function = list(evaluator.evaluate.__dict__.values())[0]._raw_f
    results = evaluate_function(str(adapter))

    assert results["scores"]["base"]["rouge1"] == 0.4
    assert results["scores"]["lora"]["rouge1"] == 0.6
    assert results["examples"][0]["base_output"] == "base answer"
    assert results["examples"][0]["lora_output"] == "adapter answer"
    assert any(call[0] == "adapter" for call in calls)
