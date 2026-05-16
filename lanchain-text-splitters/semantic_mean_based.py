# Import SemanticChunker from experimental package — splits text by semantic similarity using embeddings
from langchain_experimental.text_splitter import SemanticChunker
# Import HuggingFaceEmbeddings to create vector representations of text for the chunker
from langchain_huggingface import HuggingFaceEmbeddings
# Import dotenv to load environment variables (e.g., HF_TOKEN) from .env file
from dotenv import load_dotenv

# Load environment variables; required if using HuggingFace Hub API (e.g., gated models)
load_dotenv()

# Suppress transformers library verbose warnings (e.g., BertModel LOAD REPORT) during model loading
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Create embeddings model; all-MiniLM-L6-v2 is a fast, lightweight sentence embedding model
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Create SemanticChunker: splits text where semantic similarity drops (topic changes)
# breakpoint_threshold_amount: percentile threshold for split points (higher = fewer, larger chunks)
# min_chunk_size: minimum characters per chunk to avoid tiny fragments
chunker = SemanticChunker(embeddings=embedding, breakpoint_threshold_amount=75, min_chunk_size=100)

# Sample text with two distinct topics: AI/ML and climate change
text = '''
Artificial intelligence is transforming industries by automating tasks and providing insights from vast amounts of data. Machine learning and deep learning are at the core of this technological revolution, enabling applications such as image recognition, natural language processing, and autonomous vehicles.

Meanwhile, climate change remains one of the most pressing global challenges. Rising sea levels, extreme weather events, and loss of biodiversity threaten ecosystems and human societies. Addressing climate change requires international cooperation and the adoption of sustainable practices to reduce greenhouse gas emissions.
'''

# Split the text into semantically coherent chunks (each chunk tends to cover one topic)
chunks = chunker.split_text(text)

# Print the number of chunks produced
print(len(chunks))

# Print the list of chunk strings
print(chunks)

