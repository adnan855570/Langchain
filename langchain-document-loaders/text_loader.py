# Import TextLoader to load plain text files into LangChain documents
from langchain_community.document_loaders import TextLoader
# Import Path for cross-platform file path handling
from pathlib import Path
# Import HuggingFace LLM components for text generation
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
# Import dotenv to load environment variables (e.g., HF_TOKEN) from .env file
from dotenv import load_dotenv
# Import PromptTemplate for creating reusable prompts with placeholders
from langchain_core.prompts import PromptTemplate
# Import StrOutputParser to parse LLM output as a plain string
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file (required for HuggingFace API key)
load_dotenv()

# HuggingFace model identifier for the Llama 3 8B Instruct model
model = "meta-llama/Meta-Llama-3-8B-Instruct"

# Create a HuggingFace endpoint connection to the specified model
model = HuggingFaceEndpoint(
    repo_id=model,           # Model repository ID on HuggingFace Hub
    task="text-generation",  # Task type for the model
    max_new_tokens=512,      # Maximum number of tokens the model can generate
    temperature=0.3,         # Sampling temperature (lower = more deterministic)
)

# Wrap the endpoint in a ChatHuggingFace instance for LangChain compatibility
chat_model = ChatHuggingFace(llm=model)

# Parser to extract the raw string from the LLM response
parser = StrOutputParser()

# Create a prompt template with a placeholder for the poem content
prompt = PromptTemplate(
    template="Write a summary of the following poem: {poem}",
    input_variables=["poem"],
)

# Build file path relative to this script's folder — works regardless of run directory
file_path = Path(__file__).parent / "sample.txt"
# Create TextLoader with explicit UTF-8 encoding to handle special characters
loader = TextLoader(str(file_path), encoding="utf-8")
# Load the text file; returns a list with one Document (or more if file is split)
docs = loader.load()

# Print the full docs list (list of Document objects)
print(docs)

# Print the number of documents loaded (usually 1 for a single text file)
print(len(docs))

# Print the text content of the first document
print(docs[0].page_content)

# Print the metadata of the first document (e.g., source file path)
print(docs[0].metadata)

# Build a LangChain LCEL pipeline: prompt -> chat_model -> parser
chain = prompt | chat_model | parser

# Invoke the chain with the poem content; the LLM generates a summary
result = chain.invoke({"poem": docs[0].page_content})

# Print the LLM-generated summary
print(result)