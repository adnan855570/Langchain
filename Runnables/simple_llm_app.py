"""
Simple LLM App - Basic Prompt + LLM Flow

Minimal example: format a prompt with a variable, call the LLM, and print the result.
Uses the older completion-style OpenAI API (not chat). No LCEL chain — just manual steps.
"""

# OpenAI: completion-style LLM (takes string, returns string)
from langchain_openai import OpenAI
# PromptTemplate: parameterized prompt with {variable} placeholders
from langchain_core.prompts import PromptTemplate
# load_dotenv: loads OPENAI_API_KEY from .env file
from dotenv import load_dotenv

# Load OPENAI_API_KEY from .env
load_dotenv()

# -----------------------------------------------------------------------------
# LLM Initialization
# -----------------------------------------------------------------------------
# OpenAI: completion model (gpt-3.5-turbo-instruct); temperature controls randomness
llm = OpenAI(model="gpt-3.5-turbo-instruct", temperature=0.7)

# -----------------------------------------------------------------------------
# Prompt Template
# -----------------------------------------------------------------------------
# Single placeholder {country}; will be filled with the input value
prompt = PromptTemplate(
    template="What is the capital of {country}?",
    input_variables=["country"],
)

# -----------------------------------------------------------------------------
# Input and Execution
# -----------------------------------------------------------------------------
# The value to inject into the prompt
topic = "Pakistan"

# Format the prompt: replaces {country} with "Pakistan"
formatted_prompt = prompt.format(country=topic)

# Call the LLM: invoke() sends the prompt and returns the response string
result = llm.invoke(formatted_prompt)

# Print the result
print("Blog Post: ", result)
