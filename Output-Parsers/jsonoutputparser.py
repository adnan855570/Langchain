"""Request a JSON object from the LLM and parse it with ``JsonOutputParser``.

This script:
    - Asks the model for a single fictional character as a JSON object.
    - Uses ``JsonOutputParser`` (no explicit schema) to parse the response.
    - Falls back to ``{"raw_output": ...}`` if the model returns invalid JSON.
"""

from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import logging
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException

logging.basicConfig(level=logging.INFO)
load_dotenv()

model = "meta-llama/Meta-Llama-3-8B"

# Use ``conversational`` when the provider does not support ``text-generation``.
try:
    llm = HuggingFaceEndpoint(
        repo_id=model,
        task="conversational",
        max_new_tokens=256,
        temperature=0.0,
    )
except Exception as e:
    logging.error(f"Failed to initialize LLM: {e}")
    exit(1)

# Parser with no explicit schema; uses default format instructions.
parser = JsonOutputParser()

# Strict prompt to reduce prose; model may still return invalid JSON.
template = PromptTemplate(
    template=(
        "You are a strict JSON generator.\n"
        "Return EXACTLY one JSON object and nothing else.\n"
        "Do NOT include any explanations, descriptions, examples, prose, or markdown.\n"
        "Follow this JSON schema:\n"
        "{format_instructions}\n\n"
        "Now output the JSON for a single fictional character."
    ),
    input_variables=[],
    partial_variables={
        "format_instructions": parser.get_format_instructions(),
    },
)

prompt = template.format()

result = llm.invoke(prompt)
logging.info(f"Raw LLM output: {result}")

try:
    final_result = parser.parse(result)
except OutputParserException as e:
    # Fall back to raw output if the model returns invalid JSON.
    logging.error(f"Failed to parse JSON output: {e}")
    final_result = {"raw_output": result}

print(final_result)