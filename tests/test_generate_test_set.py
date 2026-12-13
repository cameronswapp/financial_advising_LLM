import csv
import sqlite3

import pytest

from src import create_client_database
from src import generate_test_set as generate


def test_load_test_documents_uses_reserved_profiles_and_advice_only(tmp_path, monkeypatch):
    database = tmp_path / "clients.db"
    monkeypatch.setattr(create_client_database, "DATABASE_PATH", database)
    create_client_database.main()
    docs_dir = tmp_path / "generation_docs"
    docs_dir.mkdir()
    (docs_dir / "budgeting.md").write_text("Budgeting advice", encoding="utf-8")
    (docs_dir / "person1.md").write_text("training persona", encoding="utf-8")
    (docs_dir / "missing_person.md").write_text("missing record advice", encoding="utf-8")
    monkeypatch.setattr(generate, "DATABASE_PATH", database)
    monkeypatch.setattr(generate, "DOCS_DIR", docs_dir)
    monkeypatch.setattr(generate, "PROJECT_DIR", tmp_path)

    docs = generate.load_test_documents()
    assert len(docs) == 11
    assert all(doc.metadata.get("split") == "test" for doc in docs[:10])
    assert "George Washington" in docs[0].page_content
    assert docs[0].metadata["client_id"] == 21
    assert docs[-1].page_content == "Budgeting advice"
    assert "person1" not in repr([doc.metadata for doc in docs])


def test_load_test_documents_fails_if_reserved_records_missing(tmp_path, monkeypatch):
    database = tmp_path / "empty.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE client_profiles (client_id INTEGER)")
    monkeypatch.setattr(generate, "DATABASE_PATH", database)
    monkeypatch.setattr(generate, "DOCS_DIR", tmp_path)
    with pytest.raises(ValueError, match="Expected test client IDs"):
        generate.load_test_documents()


def test_main_skips_generation_when_test_set_is_complete(tmp_path, monkeypatch, capsys):
    output = tmp_path / "test.csv"
    output.write_text("user_input,reference\n" + "q,a\n" * generate.TEST_SET_SIZE, encoding="utf-8")
    monkeypatch.setattr(generate, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(generate, "OUTPUT_PATH", output)

    generate.main()

    assert "already contains" in capsys.readouterr().out


def test_main_generates_and_appends_batches(tmp_path, monkeypatch):
    output = tmp_path / "test.csv"
    monkeypatch.setattr(generate, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(generate, "OUTPUT_PATH", output)
    monkeypatch.setattr(generate, "TEST_SET_SIZE", 3)
    monkeypatch.setattr(generate, "BATCH_SIZE", 2)
    monkeypatch.setattr(generate, "load_test_documents", lambda: [])
    monkeypatch.setattr(generate, "load_dotenv", lambda *args: None)
    monkeypatch.setattr(generate, "ChatGoogleGenerativeAI", lambda **kwargs: object())
    monkeypatch.setattr(generate, "LangchainLLMWrapper", lambda llm: object())
    monkeypatch.setattr(generate, "GoogleGenerativeAIEmbeddings", lambda **kwargs: object())
    monkeypatch.setattr(generate, "LangchainEmbeddingsWrapper", lambda embeddings: object())
    monkeypatch.setattr(generate, "KnowledgeGraph", lambda: object())
    monkeypatch.setattr(generate, "Node", lambda **kwargs: object())
    monkeypatch.setattr(generate, "NodeType", type("NodeType", (), {"DOCUMENT": "document"}))
    monkeypatch.setattr(generate, "apply_transforms", lambda *args, **kwargs: None)
    monkeypatch.setattr(generate, "HeadlinesExtractor", lambda **kwargs: object())
    monkeypatch.setattr(generate, "KeyphrasesExtractor", lambda **kwargs: object())

    class FakeFrame:
        def __init__(self, size):
            self.size = size
            self.empty = size == 0

        def __len__(self):
            return self.size

        def to_csv(self, path, mode, header, index):
            with open(path, mode, newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if header:
                    writer.writerow(["user_input", "reference"])
                writer.writerows([["generated", "answer"]] * self.size)

    class FakeTestset:
        def __init__(self, size):
            self.size = size

        def to_pandas(self):
            return FakeFrame(self.size)

    class FakeGenerator:
        def __init__(self, **kwargs):
            pass

        def generate(self, testset_size, query_distribution):
            batch_requested.append(testset_size)
            return FakeTestset(testset_size)

    batch_requested = []
    monkeypatch.setattr(generate, "TestsetGenerator", FakeGenerator)
    monkeypatch.setattr(generate, "SingleHopSpecificQuerySynthesizer", lambda **kwargs: object())

    generate.main()

    assert batch_requested == [2, 1]
    with output.open(newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 3
