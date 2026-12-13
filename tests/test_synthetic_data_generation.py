import csv

from src import synthetic_data_generation as generation


def test_load_documents_fingerprints_paths_and_contents(tmp_path):
    docs_dir = tmp_path / "generation_docs"
    docs_dir.mkdir()
    (docs_dir / "b.md").write_text("second", encoding="utf-8")
    (docs_dir / "a.md").write_text("first", encoding="utf-8")

    docs, fingerprint = generation.load_documents(docs_dir)

    assert [doc.page_content for doc in docs] == ["first", "second"]
    assert docs[0].metadata["source"] == "generation_docs/a.md"
    assert len(fingerprint) == 64
    (docs_dir / "a.md").write_text("changed", encoding="utf-8")
    _, changed_fingerprint = generation.load_documents(docs_dir)
    assert changed_fingerprint != fingerprint


def test_load_or_build_knowledge_graph_uses_cached_graph(tmp_path, monkeypatch):
    kg_path = tmp_path / "graph.json"
    fingerprint_path = tmp_path / "fingerprint.txt"
    kg_path.touch()
    fingerprint_path.write_text("abc\n", encoding="utf-8")
    cached = object()

    class FakeGraph:
        @staticmethod
        def load(path):
            assert path == str(kg_path)
            return cached

    monkeypatch.setattr(generation, "KnowledgeGraph", FakeGraph)
    assert generation.load_or_build_knowledge_graph([], "abc", kg_path, fingerprint_path, None) is cached


def test_load_or_build_knowledge_graph_builds_and_saves_on_fingerprint_change(
    tmp_path, monkeypatch
):
    kg_path = tmp_path / "graph.json"
    fingerprint_path = tmp_path / "fingerprint.txt"
    fingerprint_path.write_text("old", encoding="utf-8")
    transforms_seen = []

    class FakeGraph:
        def __init__(self):
            self.nodes = []

        def save(self, path):
            assert path == str(kg_path)
            kg_path.touch()

    monkeypatch.setattr(generation, "KnowledgeGraph", FakeGraph)
    monkeypatch.setattr(generation, "NodeType", type("NodeType", (), {"DOCUMENT": "doc"}))
    monkeypatch.setattr(generation, "Node", lambda **kwargs: kwargs)
    monkeypatch.setattr(generation, "HeadlinesExtractor", lambda **kwargs: "headlines")
    monkeypatch.setattr(generation, "KeyphrasesExtractor", lambda **kwargs: "keyphrases")
    monkeypatch.setattr(
        generation, "apply_transforms", lambda graph, transforms: transforms_seen.extend(transforms)
    )
    doc = generation.Document(page_content="advice", metadata={"source": "x.md"})

    graph = generation.load_or_build_knowledge_graph(
        [doc], "new-hash", kg_path, fingerprint_path, "llm"
    )

    assert len(graph.nodes) == 1
    assert graph.nodes[0]["properties"]["page_content"] == "advice"
    assert transforms_seen == ["headlines", "keyphrases"]
    assert fingerprint_path.read_text(encoding="utf-8") == "new-hash"


def test_count_existing_examples_handles_missing_and_existing_csv(tmp_path):
    path = tmp_path / "examples.csv"
    assert generation.count_existing_examples(path) == 0
    path.write_text("question,answer\nq1,a1\nq2,a2\n", encoding="utf-8")
    assert generation.count_existing_examples(path) == 2


def test_main_skips_gemini_when_dataset_complete(tmp_path, monkeypatch, capsys):
    output = tmp_path / "synthetic_dataset.csv"
    output.write_text("question,answer\n" + "q,a\n" * generation.TOTAL_EXAMPLES, encoding="utf-8")
    monkeypatch.setattr(generation, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(generation, "load_dotenv", lambda *args: None)
    monkeypatch.setattr(
        generation,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("should not initialize model")),
    )

    generation.main()
    assert "already contains" in capsys.readouterr().out


def test_personas_and_query_distribution_have_expected_types(monkeypatch):
    personas = generation.build_personas()
    assert [persona.name for persona in personas] == [
        "Working Professional",
        "Wealthy CEO",
        "Retired Individual",
    ]
    distribution = generation.build_query_distribution("llm")
    assert len(distribution) == 2
    assert [weight for _, weight in distribution] == [0.5, 0.5]
