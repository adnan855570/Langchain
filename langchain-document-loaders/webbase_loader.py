# Import os for environment variable manipulation
import os
# Import sys for stdout encoding configuration
import sys
# Import WebBaseLoader to fetch and parse web pages into LangChain documents
from langchain_community.document_loaders import WebBaseLoader
# Import TextLoader (unused here; may be for reference or future use)
from langchain_community.document_loaders import TextLoader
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

# Use Groq for Llama (enable at https://hf.co/settings/inference-providers)
# Create HuggingFace endpoint using Groq as the inference provider for faster inference
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",  # Llama 3.3 70B model
    task="text-generation",                        # Task type for the model
    provider="groq",                               # Use Groq for inference (fast GPU hosting)
    max_new_tokens=512,                            # Maximum tokens to generate
    temperature=0.3,                               # Sampling temperature (lower = more focused)
)

# Wrap the endpoint in a ChatHuggingFace instance for LangChain compatibility
chat_model = ChatHuggingFace(llm=llm)

# Parser to extract the raw string from the LLM response
parser = StrOutputParser()

# Create a prompt template with placeholders for question and context text
prompt = PromptTemplate(
    template="Answer the following question: {question} from the following text: {text}",
    input_variables=["question", "text"],
)

# Set USER_AGENT to identify requests (avoids warning; some sites require it)
os.environ.setdefault("USER_AGENT", "LangChain-WebLoader/1.0")

# Fix Windows console Unicode (cp1252 can't display some chars like \u2011)
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# Create WebBaseLoader with one or more URLs to fetch and parse
loader = WebBaseLoader(
    web_paths=["https://www.apple.com/macbook-pro/compare/?modelList=MacBook-Pro-14-M5,MacBook-Pro-16-M5-Pro,MacBook-Pro-16-M5-Max"],
)

# Fetch the web page(s), extract text content, and return as a list of Document objects
docs = loader.load()

# Build a LangChain LCEL pipeline: prompt -> chat_model -> parser
chain = prompt | chat_model | parser

# Truncate content to avoid token limits and API errors (Apple pages are very large)
max_chars = 12000
# Slice the page content to the first max_chars characters
text = docs[0].page_content[:max_chars]
# Append a truncation notice if the content was cut off
if len(docs[0].page_content) > max_chars:
    text += "\n\n[Content truncated...]"

# Invoke the chain with the question and truncated web page text; LLM answers based on the content
result = chain.invoke({
    "question": "What is the difference between the MacBook Pro 14-inch M5 and the MacBook Pro 16-inch M5 Pro?",
    "text": text,
})

# Print the LLM-generated answer
print(result)
