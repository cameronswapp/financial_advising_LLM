import csv
import hashlib
from pathlib import Path

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset.graph import KnowledgeGraph
from ragas.testset.graph import Node, NodeType
from ragas.testset.persona import Persona
from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer
from ragas.testset import TestsetGenerator
from ragas.testset.transforms import apply_transforms, HeadlinesExtractor, KeyphrasesExtractor

load_dotenv()

# Requires a Google API key in your .env file
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
generator_llm = LangchainLLMWrapper(llm)

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
generator_embeddings = LangchainEmbeddingsWrapper(embeddings)

project_dir = Path(__file__).resolve().parent.parent
docs_dir = project_dir / "generation_docs"
doc_paths = sorted(docs_dir.glob("*.md"))

# Load every Markdown file in generation_docs as a LangChain Document.
docs = [
    Document(
        page_content=path.read_text(encoding="utf-8"),
        metadata={"source": str(path.relative_to(docs_dir.parent))},
    )
    for path in doc_paths
]

# Reuse the transformed graph across runs. Rebuild it if any source Markdown changes.
fingerprint = hashlib.sha256()
for path in doc_paths:
    fingerprint.update(path.relative_to(project_dir).as_posix().encode("utf-8"))
    fingerprint.update(path.read_bytes())
docs_fingerprint = fingerprint.hexdigest()
kg_path = project_dir / ".generation_docs_knowledge_graph.json"
fingerprint_path = project_dir / ".generation_docs_knowledge_graph.sha256"

if (
    kg_path.exists()
    and fingerprint_path.exists()
    and fingerprint_path.read_text(encoding="utf-8").strip() == docs_fingerprint
):
    kg = KnowledgeGraph.load(str(kg_path))
else:
    kg = KnowledgeGraph()
    for doc in docs:
        kg.nodes.append(
            Node(
                type=NodeType.DOCUMENT,
                properties={
                    "page_content": doc.page_content,
                    "document_metadata": doc.metadata,
                },
            )
        )

    # Extract headlines and keyphrases so query generation can target document topics.
    headline_extractor = HeadlinesExtractor(llm=generator_llm)
    keyphrase_extractor = KeyphrasesExtractor(llm=generator_llm)
    apply_transforms(kg, transforms=[headline_extractor, keyphrase_extractor])
    kg.save(str(kg_path))
    fingerprint_path.write_text(docs_fingerprint, encoding="utf-8")

# Generate different personas for the synthetic data generation.
persona_working_professional = Persona(
    name="Working Professional",
    role_description="A client who works a desk job, earns a modest wage, and is years away from retirement. They are looking for ways to save for retirement while also building a comfortable lifestyle. They are interested in financial planning, investment options, and retirement savings strategies.",
)

persona_wealthy_ceo = Persona(
    name="Wealthy CEO",
    role_description="A high-income CEO with substantial retirement and investment savings who wants to plan for retirement. They are interested in balancing investment risk, diversifying beyond their company, managing debt, and keeping an appropriate emergency reserve.",
)

persona_retired_individual = Persona(
    name="Retired Individual",
    role_description="A retired individual who has recently left the workforce and is looking for ways to manage their retirement savings. They are interested in low-risk investment options, healthcare planning, and maintaining a comfortable lifestyle during retirement.",
)

personas = [
    persona_working_professional,
    persona_wealthy_ceo,
    persona_retired_individual,
]

# Half of the generated data should use document headlines, half should be based on keyphrases
query_distribution = [
    (
        SingleHopSpecificQuerySynthesizer(llm=generator_llm, property_name="headlines"),
        0.5,
    ),
    (
        SingleHopSpecificQuerySynthesizer(
            llm=generator_llm, property_name="keyphrases"
        ),
        0.5,
    ),
]

# Generate one batch per run and append it, up to 1,000 total examples.
total_examples = 500
batch_size = 20
output_path = project_dir / "synthetic_dataset.csv"

if output_path.exists():
    with output_path.open("r", encoding="utf-8", newline="") as output_file:
        completed_examples = sum(1 for _ in csv.DictReader(output_file))
else:
    completed_examples = 0

if completed_examples >= total_examples:
    print(f"Dataset already contains {completed_examples} examples: {output_path}")
current_batch_size = min(batch_size, max(0, total_examples - completed_examples))

generator = TestsetGenerator(
    llm=generator_llm,
    embedding_model=generator_embeddings,
    knowledge_graph=kg,
    persona_list=personas,
)

if completed_examples < total_examples:
    testset = generator.generate(
        testset_size=current_batch_size,
        query_distribution=query_distribution,
    )
    batch_df = testset.to_pandas()
    batch_df.to_csv(
        output_path,
        mode="a",
        header=not output_path.exists(),
        index=False,
    )
    print(
        f"Saved {len(batch_df)} examples; "
        f"dataset now contains {completed_examples + len(batch_df)} "
        f"of {total_examples}: {output_path}"
    )
