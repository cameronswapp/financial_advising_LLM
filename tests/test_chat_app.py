import asyncio
import json
import sqlite3

from src import chat_app


def user_class():
    cls_wrapper = list(chat_app.FinancialAdvisingChat.__dict__.values())[0]
    return cls_wrapper._user_cls


def create_db(path, records=()):
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE client_profiles (client_id INTEGER, name TEXT, age INTEGER)"
        )
        connection.executemany("INSERT INTO client_profiles VALUES (?, ?, ?)", records)


def test_lookup_client_empty_and_missing_names(tmp_path, monkeypatch):
    database = tmp_path / "clients.db"
    create_db(database)
    monkeypatch.setattr(chat_app, "REMOTE_DATABASE_PATH", str(database))

    assert chat_app.lookup_client(" ") == (
        "Please enter a name to begin.",
        "No Records Found",
        False,
    )
    status, context, no_match = chat_app.lookup_client("Unknown Person")
    assert "No matching" in status
    assert context == "No Records Found"
    assert no_match is True


def test_lookup_client_case_insensitive_and_duplicate_results(tmp_path, monkeypatch):
    database = tmp_path / "clients.db"
    create_db(database, [(1, "Michael Scott", 44)])
    monkeypatch.setattr(chat_app, "REMOTE_DATABASE_PATH", str(database))

    status, context, no_match = chat_app.lookup_client("  michael scott ")
    assert "Michael Scott" in status
    assert json.loads(context) == {"client_id": 1, "name": "Michael Scott", "age": 44}
    assert no_match is False

    with sqlite3.connect(database) as connection:
        connection.execute("INSERT INTO client_profiles VALUES (2, 'Michael Scott', 45)")
    status, context, no_match = chat_app.lookup_client("Michael Scott")
    assert "More than one" in status
    assert context == "No Records Found"
    assert no_match is False


def test_stream_answer_formats_prompt_and_yields_model_deltas():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, **kwargs):
            self.messages = messages
            return [1, 2, 3] if tokenize else "rendered prompt"

    class FakeModel:
        async def generate(self, **kwargs):
            self.request = kwargs
            yield type("Out", (), {"outputs": [type("Text", (), {"text": "hello"})()]})()
            yield type("Out", (), {"outputs": [type("Text", (), {"text": " world"})()]})()

    cls = user_class()
    instance = cls.__new__(cls)
    instance.tokenizer = Tokenizer()
    instance.model = FakeModel()
    instance.lora_request = "adapter"
    instance.sampling_params = "sampling"

    async def collect():
        return [
            part
            async for part in instance._stream_answer(
                "  What now?  ",
                [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}],
                "client context",
            )
        ]

    assert asyncio.run(collect()) == ["hello", " world"]
    sent = instance.model.request
    assert sent["prompt"] == "rendered prompt"
    assert sent["lora_request"] == "adapter"
    assert instance.tokenizer.messages[-1]["content"].endswith("Question:\nWhat now?")
    assert "client context" in instance.tokenizer.messages[-1]["content"]


def test_stream_answer_uses_no_records_fallback():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize, **kwargs):
            self.messages = messages
            return [1] if tokenize else "prompt"

    class EmptyModel:
        async def generate(self, **kwargs):
            if False:
                yield None

    cls = user_class()
    instance = cls.__new__(cls)
    instance.tokenizer = Tokenizer()
    instance.model = EmptyModel()
    instance.lora_request = None
    instance.sampling_params = None

    async def collect():
        return [part async for part in instance._stream_answer("question", [], "")]

    assert asyncio.run(collect()) == []
    assert "No Records Found" in instance.tokenizer.messages[-1]["content"]


def test_shutdown_model_stops_loaded_engine():
    cls = user_class()
    instance = cls.__new__(cls)
    class Model:
        stopped = False

        def shutdown(self):
            self.stopped = True

    instance.model = Model()
    instance.shutdown_model()
    assert instance.model.stopped


def test_shutdown_model_is_safe_before_model_load():
    cls = user_class()
    instance = cls.__new__(cls)
    instance.shutdown_model()


def test_web_builds_gradio_asgi_application():
    cls = user_class()
    instance = cls.__new__(cls)
    web_method = list(cls.__dict__["web"].__dict__.values())[0].raw_f
    app = web_method(instance)
    assert app is not None
