# Import PythonCodeTextSplitter — splits Python code while preserving structure (functions, classes, etc.)
from langchain_text_splitters import PythonCodeTextSplitter

# Sample Python code: a fibonacci function and a loop that uses it
text = '''
def fibonacci(n):
    sequence = [0, 1]
    while len(sequence) < n:
        sequence.append(sequence[-1] + sequence[-2])
    return sequence

for i, num in enumerate(fibonacci(10)):
    print(f"Fibonacci number {i}: {num}")'''

# Create splitter with chunk_size (max chars per chunk) and chunk_overlap (chars shared between adjacent chunks)
splitter = PythonCodeTextSplitter(chunk_size=100, chunk_overlap=10)

# Split the code; respects Python syntax (tries to keep functions, classes, blocks intact)
chunks = splitter.split_text(text)

# Print the number of chunks produced
print(len(chunks))

# Print the first chunk
print(chunks[0])