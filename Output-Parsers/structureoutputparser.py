"""Extract structured facts using ``StructuredOutputParser`` and ``ResponseSchema``.

This script:
    - Defines a schema with three fields (fact_1, fact_2, fact_3) via ``ResponseSchema``.
    - Uses ``StructuredOutputParser`` from ``langchain_classic`` (not ``langchain_core``).
    - Pipes prompt → LLM → parser in a chain; parsing failures will raise.
"""

from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv
import logging

from langchain_classic.output_parsers.structured import StructuredOutputParser, ResponseSchema

logging.basicConfig(level=logging.INFO)
load_dotenv()

model = "meta-llama/Meta-Llama-3-8B"

# HuggingFaceEndpoint with ``conversational`` task for provider compatibility.
llm = HuggingFaceEndpoint(
        repo_id=model,
        task="conversational",
        max_new_tokens=256,
        temperature=0.2,
)

# Define the expected output keys and descriptions.
schema = [
    ResponseSchema(name="fact_1", description="fact 1 about the topic"),
    ResponseSchema(name="fact_2", description="fact 2 about the topic"),
    ResponseSchema(name="fact_3", description="fact 3 about the topic"),
]
parser = StructuredOutputParser.from_response_schemas(schema)

# Prompt instructs the model to output only raw JSON (no prose).
template = PromptTemplate(
    template=(
        "You are a strict JSON generator. Output ONLY a raw JSON object — no prose, "
        "no markdown, no explanation, no code fences.\n\n"
        "Give exactly 3 facts about {topic}.\n\n"
        "{format_instructions}"
    ),
    input_variables=["topic"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# Chain: prompt → LLM → StructuredOutputParser (returns dict with fact_1, fact_2, fact_3).
chain = template | llm | parser
result = chain.invoke({"topic": "black hole"})

print(result)