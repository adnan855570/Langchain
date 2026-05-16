"""
Sequential Chain — Multi-Step Linear Pipeline
=============================================

Demonstrates a linear chain where the output of one step feeds directly into
the next. Useful for workflows like: generate report → summarize report.
Each step consumes the previous step's output as input.

Architecture:  topic → [prompt1 → LLM → parser] → text → [prompt2 → LLM → parser] → summary
"""

# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# -----------------------------------------------------------------------------
# Model Configuration
# -----------------------------------------------------------------------------
model = "meta-llama/Meta-Llama-3-8B-Instruct"

llm = HuggingFaceEndpoint(
    repo_id=model,
    task="conversational",
    max_new_tokens=500,
    temperature=0.2,
)
# ChatHuggingFace required for chat-style models (e.g., Instruct variants)
chat_model = ChatHuggingFace(llm=llm)

# -----------------------------------------------------------------------------
# Prompt Templates
# -----------------------------------------------------------------------------
# Step 1: Generate a detailed report. Input: topic (user-provided)
prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"],
)

# Step 2: Summarize the report. Input: text (output from step 1)
# Note: variable name "text" must match what step 1 produces when chained
prompt2 = PromptTemplate(
    template="Generate a five line summary on the following text: {text}",
    input_variables=["text"],
)

# -----------------------------------------------------------------------------
# Output Parser
# -----------------------------------------------------------------------------
parser = StrOutputParser()

# -----------------------------------------------------------------------------
# Chain Construction
# -----------------------------------------------------------------------------
# Linear composition: each | passes output to the next runnable.
# Step 1: {"topic": "..."} → prompt1 → chat_model → parser → str (report)
# Step 2: str flows to prompt2 as {text} → chat_model → parser → str (summary)
# StrOutputParser returns a plain string, which prompt2 accepts as {text}
chain = prompt1 | chat_model | parser | prompt2 | chat_model | parser

# -----------------------------------------------------------------------------
# Execution
# -----------------------------------------------------------------------------
result = chain.invoke({"topic": "Unemployment in Pakistan"})
print(result)
