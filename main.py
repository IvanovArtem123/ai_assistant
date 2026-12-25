from enum import StrEnum
import os
from pathlib import Path
import sys

from google import genai
from google.genai import types
from dotenv import load_dotenv
from pgvector import Vector
import psycopg
from pgvector.psycopg import register_vector

from constants import DIMENSIONS, EMBEDDING_MODEL, DATABASE_URL


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"


def embed(texts: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    with genai.Client(api_key=os.getenv("GEMINI_API_KEY")) as client:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=DIMENSIONS)
        )
    return [embedding.values for embedding in response.embeddings]

def index_documents():
    """Индексируем документы из папки data/docs и сохраняем их в базе данных."""
    paths = (BASE_DIR / "data" / "docs").glob("*")
    doc_texts = [path.read_text(encoding="utf-8") for path in paths if path.is_file()]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({DIMENSIONS}) NOT NULL
            )
        """)
        register_vector(conn)
        vectors = embed(texts=doc_texts,
                        task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENT)
        for text, vector in zip(doc_texts, vectors):
            conn.execute("""
                INSERT INTO chunks (content, embedding)
                VALUES (%s, %s)
            """, (text, Vector(vector)))


def search(query: str, top_k: int = 3):
    """Ищем наиболее релевантные документы в базе данных по запросу."""
    with psycopg.connect(DATABASE_URL) as conn:
        register_vector(conn)
        query_embedding = Vector(embed(texts=[query],
                                       task_type=EmbeddingTaskType.RETRIEVAL_QUERY)[0])
        return conn.execute("""
            SELECT id, content, embedding <=> %s AS distance
            FROM chunks
            LIMIT %s
            """, (query_embedding, top_k)).fetchall()


def main():
    if "index" in sys.argv:
        index_documents()
        print("Документы проиндексированы и сохранены в базе данных.")
        return
    while True:
        query = input("Введите запрос (или 'exit' для выхода): ")
        if query.lower() == "exit":
            break
        for id, content, distance in search(query):
            print(f"ID: {id}, Расстояние: {distance:.4f}\nСодержимое: {content}\n")


if __name__ == "__main__":
    main()
