"""Extract structured person data (name, age, email) from free-form text using Pydantic.

This script:
    - Defines a ``Person`` Pydantic model as the output schema.
    - Uses ``PydanticOutputParser`` to convert LLM output into a validated ``Person`` instance.
    - Requires ``ChatHuggingFace`` because many hosted models only support the chat API.
"""

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from langchain_core.exceptions import OutputParserException
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.output_parsers.pydantic import PydanticOutputParser

load_dotenv()

# Use an instruction-tuned chat model; base models (e.g. Meta-Llama-3-8B) are not chat models.
model = "meta-llama/Llama-3.1-8B-Instruct"

# ChatHuggingFace routes through the chat API; raw HuggingFaceEndpoint uses text-generation.
llm = HuggingFaceEndpoint(
    repo_id=model,
    task="conversational",
    max_new_tokens=256,
    temperature=0.2,
)
chat_model = ChatHuggingFace(llm=llm)

# Pydantic schema for the extracted person data.
class Person(BaseModel):
    name: str = Field(description="The name of the person")
    age: int = Field(description="The age of the person", gt=0)
    email: str = Field(description="The email of the person")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template=(
        "Output ONLY a raw JSON object — no prose, no markdown, no code fences.\n\n"
        "Extract the name, age, and email of the person from the following text:\n{text}\n\n"
        "{format_instructions}"
    ),
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# Input text must contain extractable name, age, and email.
input_text = "My colleague Sarah Chen is 28 years old. You can reach her at sarah.chen@company.com."

# Chain: template → chat model → Pydantic parser (returns a ``Person`` instance).
chain = template | chat_model | parser
result = chain.invoke({"text": input_text})

print(result)