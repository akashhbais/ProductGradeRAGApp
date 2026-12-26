from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()

client = OpenAI()
EMBED_MODEL = "text-embedding-3-large"

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_and_chunk_pdf(path: str) -> tuple[list[str], list[str]]:
    """Return the chunks and, for each chunk, the page it came from."""
    chunks, pages = [], []
    for number, doc in enumerate(PDFReader().load_data(file=path), 1):
        if not doc.text.strip():
            continue
        parts = splitter.split_text(doc.text)
        chunks.extend(parts)
        pages.extend([str(doc.metadata.get("page_label", number))] * len(parts))
    return chunks, pages


def embed_texts(texts: list[str], batch_size: int = 100) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), batch_size):
        response = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + batch_size])
        vectors.extend(item.embedding for item in response.data)
    return vectors