# Import RecursiveCharacterTextSplitter — splits text by trying separators in order (paragraphs, lines, sentences, words)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Sample text to split; contains multiple lines/sentences
text = """
The quick brown fox jumps over the lazy dog.
Python is a powerful programming language for AI and data science.
LangChain helps build LLM-powered apps by chaining components together.
Text splitting is important for efficient document processing.
Each line in this text provides test data for text splitting.
"""

# Create splitter: recursively tries separators (\n\n, \n, ". ", " ", "") to respect natural structure
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)

# Split the text into chunks; overlap helps preserve context at chunk boundaries
chunks = splitter.split_text(text)

# Print the number of chunks produced
print(len(chunks))

# Print the full list of chunk strings
print(chunks)