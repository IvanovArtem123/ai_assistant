import os

from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768

DATABASE_URL = os.environ["DATABASE_URL"]
