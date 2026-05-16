"""
RunnableBranch - Conditional Routing Based on Input

Routes the flow to different chains depending on a condition. Here: if the
report has more than 300 words, it gets summarized; otherwise it passes through.
"""

# HuggingFaceEndpoint: cloud LLM via HF Inference API
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
# PromptTemplate: parameterized prompts with {variable} placeholders
from langchain_core.prompts import PromptTemplate
# load_dotenv: loads API keys from .env file
from dotenv import load_dotenv
# StrOutputParser: extracts plain text from LLM's AIMessage
from langchain_core.output_parsers import StrOutputParser
# RunnablePassthrough: forwards input unchanged; RunnableBranch: conditional routing
from langchain_core.runnables import RunnablePassthrough, RunnableSequence, RunnableParallel, RunnableLambda, RunnableBranch

# Load HUGGINGFACEHUB_API_TOKEN and other env vars from .env
load_dotenv()

# -----------------------------------------------------------------------------
# Prompt Templates
# -----------------------------------------------------------------------------
# First prompt: generates a detailed report given a topic
prompt1 = PromptTemplate(
    template="Write a detailed report on {topic}?",
    input_variables=["topic"],
)

# Second prompt: summarizes text (used when report is too long)
prompt2 = PromptTemplate(
    template="Summarize the following text \n {text}?",
    input_variables=["text"],
)

# -----------------------------------------------------------------------------
# LLM Setup
# -----------------------------------------------------------------------------
# HuggingFaceEndpoint: connects to Groq for fast Llama inference
model = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.3-70B-Instruct",
    task="text-generation",
    provider="groq",
    max_new_tokens=100,
    temperature=0.5,
)

# ChatHuggingFace: wraps endpoint for LangChain's chat interface (messages in/out)
model = ChatHuggingFace(llm=model)

# StrOutputParser: converts AIMessage to plain string for downstream use
parser = StrOutputParser()

# -----------------------------------------------------------------------------
# Chain 1: Report Generator
# -----------------------------------------------------------------------------
# Sequential chain: topic → prompt1 → LLM → parser → report string
report_chain = RunnableSequence(prompt1, model, parser)

# -----------------------------------------------------------------------------
# Chain 2: Conditional Branch
# -----------------------------------------------------------------------------
# RunnableBranch: (condition, chain_if_true), (condition, chain_if_true), ... default_chain
# Condition: lambda checks if input has > 300 words
# If true: run summarization chain (prompt2 → model → parser)
# If false: RunnablePassthrough() returns input unchanged
branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough()
)

# -----------------------------------------------------------------------------
# Final Chain: Report → Branch
# -----------------------------------------------------------------------------
# First generates report, then conditionally summarizes if too long
final_chain = RunnableSequence(report_chain, branch_chain)

# Invoke with topic (for report) and text (used if branch takes summarization path)
result = final_chain.invoke({"topic": "Ai", "text": "The sky is blue and the grass is green."})

print(result)
