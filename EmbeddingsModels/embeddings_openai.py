"""
OpenAI Embeddings - Single Query Example

Demonstrates how to convert a single text string into a vector embedding using
OpenAI's text-embedding-3-large model. Embeddings are numerical representations
of text that capture semantic meaning, useful for search, similarity, and RAG.
"""

from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Initialize the embedding model (dimensions=32 reduces size/cost for simple use cases)
embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

# embed_query() converts a single string into a vector (list of floats)
result = embedding.embed_query("Islamabad is the capital of Pakistan")

print(str(result))