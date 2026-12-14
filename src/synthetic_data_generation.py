"""Generate and append one Ragas batch from the project's advice documents."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.persona import Persona
from ragas.testset.synthesizers.single_hop.specific import (
    SingleHopSpecificQuerySynthesizer,
)
from ragas.testset.transforms import (
    HeadlinesExtractor,
    KeyphrasesExtractor,
    apply_transforms,
)


PROJECT_DIR = Path(__file__).resolve().parent.parent
TOTAL_EXAMPLES = 500
BATCH_SIZE = 20


def load_documents(docs_dir: Path) -> tuple[list[Document], str]:
    """Read Markdown sources and return documents plus a content fingerprint."""
    # The digest changes when filenames or contents change, letting the caller
    # detect when a cached graph no longer represents the current sources.
    doc_paths = sorted(docs_dir.glob("*.md"))
    fingerprint = hashlib.sha256()
    docs = []
    for path in doc_paths:
        relative_path = path.relative_to(docs_dir.parent).as_posix()
        content = path.read_bytes()
        fingerprint.update(relative_path.encode("utf-8"))
        fingerprint.update(content)
        docs.append(
            Document(
                page_content=content.decode("utf-8"),
                metadata={"source": relative_path},
            )
        )
    return docs, fingerprint.hexdigest()


def load_or_build_knowledge_graph(
    docs: list[Document],
    docs_fingerprint: str,
    kg_path: Path,
    fingerprint_path: Path,
    generator_llm: Any,
) -> KnowledgeGraph:
    """Reuse a graph only when its source-document fingerprint still matches."""
    # Reuse expensive extracted metadata only if all source documents match.
    if (
        kg_path.exists()
        and fingerprint_path.exists()
        and fingerprint_path.read_text(encoding="utf-8").strip() == docs_fingerprint
    ):
        return KnowledgeGraph.load(str(kg_path))

    # Each Markdown file becomes a document node, then Ragas adds extracted
    # headlines/keyphrases that the query synthesizers can target.
    knowledge_graph = KnowledgeGraph()
    for doc in docs:
        knowledge_graph.nodes.append(
            Node(
                type=NodeType.DOCUMENT,
                properties={
                    "page_content": doc.page_content,
                    "document_metadata": doc.metadata,
                },
            )
        )

    apply_transforms(
        knowledge_graph,
        transforms=[
            HeadlinesExtractor(llm=generator_llm),
            KeyphrasesExtractor(llm=generator_llm),
        ],
    )
    knowledge_graph.save(str(kg_path))
    fingerprint_path.write_text(docs_fingerprint, encoding="utf-8")
    return knowledge_graph


def count_existing_examples(output_path: Path) -> int:
    # DictReader skips the CSV header, so this counts data rows only.
    if not output_path.exists():
        return 0
    with output_path.open("r", encoding="utf-8", newline="") as output_file:
        return sum(1 for _ in csv.DictReader(output_file))


def build_personas() -> list[Persona]:
    return [
        Persona(
            name="Working Professional",
            role_description=(
                "A client who works a desk job, earns a modest wage, and is years "
                "away from retirement. They want to save for retirement while "
                "building a comfortable lifestyle, and are interested in financial "
                "planning, investment options, and retirement savings strategies."
            ),
        ),
        Persona(
            name="Wealthy CEO",
            role_description=(
                "A high-income CEO with substantial retirement and investment "
                "savings who wants to plan for retirement. They are interested in "
                "balancing investment risk, diversifying beyond their company, "
                "managing debt, and keeping an appropriate emergency reserve."
            ),
        ),
        Persona(
            name="Retired Individual",
            role_description=(
                "A retired individual who has left the workforce and wants to "
                "manage retirement savings. They are interested in lower-risk "
                "investment options, healthcare planning, and maintaining a "
                "comfortable lifestyle during retirement."
            ),
        ),
    ]


def build_query_distribution(generator_llm: Any) -> list[tuple[Any, float]]:
    return [
        (
            SingleHopSpecificQuerySynthesizer(
                llm=generator_llm, property_name="headlines"
            ),
            0.5,
        ),
        (
            SingleHopSpecificQuerySynthesizer(
                llm=generator_llm, property_name="keyphrases"
            ),
            0.5,
        ),
    ]


def main() -> None:
    # Load local API credentials without putting secrets in source control.
    load_dotenv(PROJECT_DIR / ".env")

    output_path = PROJECT_DIR / "synthetic_dataset.csv"
    completed_examples = count_existing_examples(output_path)
    if completed_examples >= TOTAL_EXAMPLES:
        print(f"Dataset already contains {completed_examples} examples: {output_path}")
        return

    # Configure generation and embedding clients used by Ragas.
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    generator_llm = LangchainLLMWrapper(llm)
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    generator_embeddings = LangchainEmbeddingsWrapper(embeddings)

    docs, docs_fingerprint = load_documents(PROJECT_DIR / "generation_docs")
    knowledge_graph = load_or_build_knowledge_graph(
        docs,
        docs_fingerprint,
        PROJECT_DIR / ".generation_docs_knowledge_graph.json",
        PROJECT_DIR / ".generation_docs_knowledge_graph.sha256",
        generator_llm,
    )
    generator = TestsetGenerator(
        llm=generator_llm,
        embedding_model=generator_embeddings,
        knowledge_graph=knowledge_graph,
        persona_list=build_personas(),
    )
    # Generate only the remaining amount, capped at one manageable batch.
    current_batch_size = min(BATCH_SIZE, TOTAL_EXAMPLES - completed_examples)
    testset = generator.generate(
        testset_size=current_batch_size,
        query_distribution=build_query_distribution(generator_llm),
    )
    batch_df = testset.to_pandas()
    batch_df.to_csv(
        output_path,
        mode="a",
        header=not output_path.exists(),
        index=False,
    )
    print(
        f"Saved {len(batch_df)} examples; dataset now contains "
        f"{completed_examples + len(batch_df)} of {TOTAL_EXAMPLES}: {output_path}"
    )


if __name__ == "__main__":
    main()
