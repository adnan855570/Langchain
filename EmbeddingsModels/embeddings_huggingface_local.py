"""
Hugging Face Embeddings - Local Model Example

Uses a local sentence-transformers model (no API key needed) to generate embeddings.
The model runs on your machine - good for privacy, offline use, and avoiding API costs.
First run will download the model (~80MB) to your Hugging Face cache.
"""

from langchain_huggingface import HuggingFaceEmbeddings

# all-MiniLM-L6-v2 is a lightweight, fast model suitable for semantic similarity
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "Islamabad is the capital of Pakistan",
    "Lahore is the capital of Pakistan",
    "Karachi is the capital of Pakistan"
]

# Converts each document into a 384-dimensional vector
vector = embedding.embed_documents(documents)

print(str(vector))