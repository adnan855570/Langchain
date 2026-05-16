"""
RunnableSequence - Sequential Chain (Pipeline)

Runs steps one after another; each step's output becomes the next step's input.
Here: generate a joke → then summarize that joke in a single linear flow.
"""

# HuggingFaceEndpoint: cloud LLM via HF Inference API
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
# PromptTemplate: parameterized prompts with {variable} placeholders
from langchain_core.prompts import PromptTemplate
# load_dotenv: loads API keys from .env file
from dotenv import load_dotenv
# StrOutputParser: extracts plain text from LLM's AIMessage
from langchain_core.output_parsers import StrOutputParser
# RunnableSequence: chains steps sequentially (can use | operator)
from langchain_core.runnables import RunnableSequence

# Load HUGGINGFACEHUB_API_TOKEN and other env vars from .env
load_dotenv()

# -----------------------------------------------------------------------------
# Prompt Templates
# -----------------------------------------------------------------------------
# First prompt: generates a joke given a topic
prompt1 = PromptTemplate(
    template="Write a joke about {topic}?",
    input_variables=["topic"],
)

# Second prompt: summarizes the joke; {joke} receives output from first LLM call
prompt2 = PromptTemplate(
    template="Summarize the following joke: {joke}",
    input_variables=["joke"],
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

# ChatHuggingFace: wraps endpoint for LangChain's chat interface
model = ChatHuggingFace(llm=model)

# StrOutputParser: converts AIMessage to plain string
parser = StrOutputParser()

# -----------------------------------------------------------------------------
# Sequential Chain
# -----------------------------------------------------------------------------
# Flow: topic → prompt1 → model → parser → joke string
#       → prompt2 (joke injected) → model → parser → summary string
# Each step receives the output of the previous step automatically
chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)

# Invoke with topic; result is the final summary string
print(chain.invoke({"topic": "Ai"}))
