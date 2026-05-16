"""
Simple Chain — LangChain LCEL Fundamentals
==========================================

Demonstrates the most basic LangChain pattern: a linear pipeline where a single
prompt is sent to an LLM and the raw text response is parsed. This is the
foundational building block for all other chain types.

Architecture:  Input → PromptTemplate → LLM → StrOutputParser → Output
"""

# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser

# Load environment variables (e.g., HUGGINGFACEHUB_API_TOKEN) from .env file
load_dotenv()

# -----------------------------------------------------------------------------
# Model Configuration
# -----------------------------------------------------------------------------
# Hugging Face model identifier — the specific LLM to use for inference
model = "meta-llama/Meta-Llama-3-8B"

# HuggingFaceEndpoint: low-level API client that communicates with Hugging Face
# Inference API. Handles HTTP requests, retries, and response parsing.
llm = HuggingFaceEndpoint(
    repo_id=model,           # Model repository on Hugging Face Hub
    task="conversational",   # Task type affects input/output formatting
    max_new_tokens=256,      # Maximum tokens the model can generate
    temperature=0.2,         # Lower = more deterministic; higher = more creative
)

# ChatHuggingFace: wraps the endpoint to expose the standard LangChain
# ChatModel interface (messages in, AIMessage out). Required for chat-style
# prompts; raw endpoint used here for simple completion-style flows.
chat_model = ChatHuggingFace(llm=llm)

# -----------------------------------------------------------------------------
# Prompt Template
# -----------------------------------------------------------------------------
# PromptTemplate: parameterized string with placeholders. Variables are
# injected at invoke time. Use {var} for variables; {{var}} to escape.
prompt = PromptTemplate(
    template="Generate five interesting facts about {country}? and use bullet points to list them out.",
    input_variables=["country"],  # Required keys that must be provided at invoke
)

# -----------------------------------------------------------------------------
# Output Parser
# -----------------------------------------------------------------------------
# StrOutputParser: extracts the content string from LLM response objects
# (e.g., AIMessage.content). Converts structured response to plain str.
parser = StrOutputParser()

# -----------------------------------------------------------------------------
# Chain Construction (LCEL)
# -----------------------------------------------------------------------------
# LCEL (LangChain Expression Language): use | to compose runnables.
# Data flows left-to-right. Each step's output becomes the next step's input.
# Flow: dict → prompt (str) → llm (AIMessage) → parser (str)
chain = prompt | llm | parser

# -----------------------------------------------------------------------------
# Execution
# -----------------------------------------------------------------------------
result = chain.invoke({"country": "France"})
print(result)

# Optional: visualize the chain as an ASCII graph (useful for debugging)
chain.get_graph().print_ascii()
