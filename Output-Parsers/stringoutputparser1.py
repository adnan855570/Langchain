"""Chained pipeline using ``StrOutputParser``: report → summarize.

This script:
    - Builds a chain: topic → report prompt → LLM → StrOutputParser → summary prompt → LLM → StrOutputParser.
    - ``StrOutputParser`` passes the LLM output through as a plain string (no parsing).
    - The final output is the five-line summary string.
"""

from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import logging
from langchain_core.output_parsers import StrOutputParser

logging.basicConfig(level=logging.INFO)
load_dotenv()

model = "meta-llama/Meta-Llama-3-8B"

# Use ``conversational`` when the provider does not support ``text-generation``.
try:
    llm = HuggingFaceEndpoint(
        repo_id=model,
        task="conversational",
        max_new_tokens=256,
        temperature=0.2,
    )
except Exception as e:
    logging.error(f"Failed to initialize LLM: {e}")
    exit(1)

template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"],
)

# 2nd prompt: summarize a given piece of text in five lines
template2 = PromptTemplate(
    template="Write a five line summary on the following text:\n{text}",
    input_variables=["text"],
)

# StrOutputParser passes LLM output through as a string (no parsing).
parser = StrOutputParser()

# Pipeline: topic → report → string → summary prompt → summary → string.
chain = template1 | llm | parser | template2 | llm | parser

result = chain.invoke({"topic": "black hole"})
print(result)