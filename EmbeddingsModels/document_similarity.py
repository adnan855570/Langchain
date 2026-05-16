"""
Document Similarity Search using Embeddings

Demonstrates semantic search: given a query, find the most relevant document from
a collection. Uses cosine similarity to compare query embedding with document
embeddings - higher score means more semantically similar content.
"""

from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# Higher dimensions (300) capture more nuance for similarity tasks
embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=300)

# Knowledge base - documents to search through
documents = [
    "Islamabad is the capital of Pakistan.",
    "Lahore is known as the heart of Pakistan and is famous for its vibrant culture.",
    "Karachi is the largest city in Pakistan and its main financial hub.",
    "The Indus River flows through Pakistan, supporting its agriculture.",
    "The Faisal Mosque in Islamabad is one of the largest mosques in the world."
]

# User's search query
query = 'tell me about the capital of Pakistan'

# Step 1: Convert documents and query to vectors
doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

# Step 2: Compute cosine similarity (1.0 = identical, 0 = unrelated)
scores = cosine_similarity([query_embedding], doc_embeddings)[0]

# Step 3: Find the document with highest similarity score
index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]

print(query)
print(documents[index])
print("similarity score is:", score)



