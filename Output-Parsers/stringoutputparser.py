"""Two-step pipeline: generate a detailed report on a topic, then summarize it.

This script:
    - Uses two sequential prompts: first to write a report, then to summarize it.
    - Invokes the LLM twice (no output parser; raw string output).
    - Requires ``task="conversational"`` for many hosted models; change to
      ``text-generation`` if your provider supports it.
"""

from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO)
load_dotenv()

# Model identifier for the Hugging Face Inference API.
model = "meta-llama/Meta-Llama-3-8B"

# Initialize the LLM. Use ``conversational`` if ``text-generation`` is not supported.
try:
    llm = HuggingFaceEndpoint(
        repo_id=model,
        task="text-generation",
        max_new_tokens=256,
        temperature=0.2,
    )
except Exception as e:
    logging.error(f"Failed to initialize LLM: {e}")
    exit(1)

# --- Step 1: Generate a detailed report ---
template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"],
)

# --- Step 2: Summarize the report in five lines ---
template2 = PromptTemplate(
    template="Write a five line summary on the following text:\n{text}",
    input_variables=["text"],
)

# Invoke the model twice: first for the report, then for the summary.
try:
    prompt1 = template1.format(topic="black hole")
    report = llm.invoke(prompt1)
    logging.info(f"Report: {report}")
except Exception as e:
    logging.error(f"Failed to generate report: {e}")
    exit(1)

try:
    prompt2 = template2.format(text=report)
    summary = llm.invoke(prompt2)
    logging.info(f"Summary: {summary}")
except Exception as e:
    logging.error(f"Failed to generate summary: {e}")
    exit(1)

print(summary)