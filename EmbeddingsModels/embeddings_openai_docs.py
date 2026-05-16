"""
OpenAI Embeddings - Batch Documents Example

Demonstrates how to convert multiple documents into vector embeddings in a single
API call. Use embed_documents() instead of embed_query() when processing many
texts at once - it's more efficient than calling embed_query() in a loop.
"""

from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Initialize the embedding model
embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

# List of documents to convert into vectors
documents = [
    "Islamabad is the capital of Pakistan",
    "Lahore is the capital of Pakistan",
    "Karachi is the capital of Pakistan"
]

# embed_documents() converts multiple strings to vectors in one batch (cost-effective)
result = embedding.embed_documents(documents)

print(str(result))