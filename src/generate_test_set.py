"""Generate a synthetic test CSV from reserved profiles and advice documents."""

import csv
import json
import re
import sqlite3
from pathlib import Path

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
DATABASE_PATH = PROJECT_DIR / "client_profiles.db"
DOCS_DIR = PROJECT_DIR / "generation_docs"
OUTPUT_PATH = PROJECT_DIR / "synthetic_test_data.csv"
TEST_CLIENT_IDS = range(21, 31)
TEST_SET_SIZE = 100
BATCH_SIZE = 20


def load_test_documents() -> list[Document]:
    """Load the reserved database records and general financial guidance."""
    # IDs 21-30 are reserved for testing, separate from training-profile IDs.
    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT * FROM client_profiles
            WHERE client_id BETWEEN ? AND ?
            ORDER BY client_id
            """,
            (TEST_CLIENT_IDS.start, TEST_CLIENT_IDS.stop - 1),
        ).fetchall()

    actual_ids = [row["client_id"] for row in rows]
    expected_ids = list(TEST_CLIENT_IDS)
    if actual_ids != expected_ids:
        raise ValueError(
            f"Expected test client IDs {expected_ids}, found {actual_ids}. "
            "Run 'uv run src/create_client_database.py' first if the test rows are missing."
        )

    # Convert each SQLite row to readable JSON so Ragas receives profile facts
    # as document text while retaining source metadata for traceability.
    documents = [
        Document(
            page_content=(
                "Synthetic client profile record:\n"
                + json.dumps(dict(row), indent=2)
            ),
            metadata={
                "source": f"client_profiles.db:client_id={row['client_id']}",
                "client_id": row["client_id"],
                "split": "test",
            },
        )
        for row in rows
    ]

    # Use the general guidance documents, never the person*.md training profiles.
    advice_paths = sorted(
        path
        for path in DOCS_DIR.glob("*.md")
        if not re.fullmatch(r"person\d+", path.stem)
        and path.stem != "missing_person"
    )
    documents.extend(
        Document(
            page_content=path.read_text(encoding="utf-8"),
            metadata={"source": str(path.relative_to(PROJECT_DIR))},
        )
        for path in advice_paths
    )
    return documents


def main() -> None:
    # Resume from the existing CSV count so separate runs can fill the target
    # without overwriting completed examples.
    load_dotenv(PROJECT_DIR / ".env")

    if OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("r", encoding="utf-8", newline="") as output_file:
            completed_samples = sum(1 for _ in csv.DictReader(output_file))
    else:
        completed_samples = 0

    if completed_samples >= TEST_SET_SIZE:
        print(
            f"Test set already contains {completed_samples} samples: {OUTPUT_PATH}"
        )
        return

    # Ragas uses Gemini for question/answer generation and embeddings for
    # selecting relevant passages from the knowledge graph.
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    generator_llm = LangchainLLMWrapper(llm)
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    generator_embeddings = LangchainEmbeddingsWrapper(embeddings)

    # Build a fresh graph from the selected test records plus general advice.
    knowledge_graph = KnowledgeGraph()
    for document in load_test_documents():
        knowledge_graph.nodes.append(
            Node(
                type=NodeType.DOCUMENT,
                properties={
                    "page_content": document.page_content,
                    "document_metadata": document.metadata,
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

    # Personas guide variation in the synthetic questions, not database IDs.
    personas = [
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

    # Split generation evenly between questions based on extracted headlines
    # and questions based on keyphrases.
    query_distribution = [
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

    generator = TestsetGenerator(
        llm=generator_llm,
        embedding_model=generator_embeddings,
        knowledge_graph=knowledge_graph,
        persona_list=personas,
    )

    # Append modest batches to reduce the impact of API limits or interruptions.
    while completed_samples < TEST_SET_SIZE:
        batch_size = min(BATCH_SIZE, TEST_SET_SIZE - completed_samples)
        testset = generator.generate(
            testset_size=batch_size,
            query_distribution=query_distribution,
        )
        testset_df = testset.to_pandas()
        if testset_df.empty:
            print("Generation returned an empty batch; stopping so you can retry.")
            break

        testset_df.to_csv(
            OUTPUT_PATH,
            mode="a",
            header=not OUTPUT_PATH.exists(),
            index=False,
        )
        completed_samples += len(testset_df)
        print(
            f"Appended {len(testset_df)} samples; test set now contains "
            f"{completed_samples} of {TEST_SET_SIZE}: {OUTPUT_PATH}"
        )


if __name__ == "__main__":
    main()
