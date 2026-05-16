"""
Parallel Chain — Concurrent Multi-Branch Execution
==================================================

Demonstrates RunnableParallel: multiple independent chains run concurrently
with the same input. Results are collected into a single dict. Ideal for
generating multiple outputs (facts, argument, capital) in one invocation
without sequential latency.

Architecture:  {"country": "X"} → [fact_chain, argument_chain, capital_chain] (parallel)
               → {"fact": str, "argument": str, "capital": str}
"""

# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

# -----------------------------------------------------------------------------
# Model Configuration — Two Distinct LLMs
# -----------------------------------------------------------------------------
# Model 1: Meta Llama 3 — used for facts and capital queries
model1 = "meta-llama/Meta-Llama-3-8B-Instruct"

llm = HuggingFaceEndpoint(
    repo_id=model1,
    task="conversational",
    max_new_tokens=500,
    temperature=0.2,
)
chat_model1 = ChatHuggingFace(llm=llm)

# Model 2: Qwen 2.5 — used for persuasive argument generation
# Using different models showcases model specialization and load distribution
model2 = "Qwen/Qwen2.5-7B-Instruct"

llm2 = HuggingFaceEndpoint(
    repo_id=model2,
    task="conversational",
    max_new_tokens=500,
    temperature=0.2,
)
chat_model2 = ChatHuggingFace(llm=llm2)

# -----------------------------------------------------------------------------
# Prompt Templates — All Share the Same Input Variable
# -----------------------------------------------------------------------------
# Each prompt uses {country}; RunnableParallel passes the same input to all branches
prompt1 = PromptTemplate(
    template="List 5 surprising facts about {country}, with a brief explanation for each.",
    input_variables=["country"],
)

prompt2 = PromptTemplate(
    template="Write a persuasive argument for why {country} is important in today's world.",
    input_variables=["country"],
)

prompt3 = PromptTemplate(
    template="What is the capital of {country}?",
    input_variables=["country"],
)

# -----------------------------------------------------------------------------
# Output Parser
# -----------------------------------------------------------------------------
parser = StrOutputParser()

# -----------------------------------------------------------------------------
# Parallel Chain Construction
# -----------------------------------------------------------------------------
# RunnableParallel: dict of runnables. Each runs with the same input.
# Keys become the output dict keys. All branches execute concurrently.
# fact:     prompt1 → chat_model1 (Llama) → parser
# argument: prompt2 → chat_model2 (Qwen)  → parser
# capital:  prompt3 → chat_model1 (Llama) → parser
chain = RunnableParallel({
    "fact": prompt1 | chat_model1 | parser,
    "argument": prompt2 | chat_model2 | parser,
    "capital": prompt3 | chat_model1 | parser,
})

# -----------------------------------------------------------------------------
# Execution
# -----------------------------------------------------------------------------
result = chain.invoke({"country": "Pakistan"})
print(result)
