"""
RunnableParallel - Run Multiple Chains Independently

Runs multiple chains in parallel with the SAME input. Each branch gets the input
dict and produces its own output; results are combined into a single dict.
"""

# HuggingFaceEndpoint: cloud LLM via HF Inference API
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
# PromptTemplate: parameterized prompts with {variable} placeholders
from langchain_core.prompts import PromptTemplate
# load_dotenv: loads API keys from .env file
from dotenv import load_dotenv
# StrOutputParser: extracts plain text from LLM's AIMessage
from langchain_core.output_parsers import StrOutputParser
# RunnableParallel: runs multiple runnables with same input; RunnableSequence: chains steps
from langchain_core.runnables import RunnableSequence, RunnableParallel

# Load HUGGINGFACEHUB_API_TOKEN and other env vars from .env
load_dotenv()

# -----------------------------------------------------------------------------
# Prompt Templates
# -----------------------------------------------------------------------------
# First prompt: generates a tweet about the topic
prompt1 = PromptTemplate(
    template="Generate a tweet about {topic}?",
    input_variables=["topic"],
)

# Second prompt: generates a LinkedIn post about the topic
prompt2 = PromptTemplate(
    template="Generate a LinkedIn post about {topic}",
    input_variables=["topic"],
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
# Parallel Chain
# -----------------------------------------------------------------------------
# RunnableParallel: runs BOTH chains with the SAME input {"topic": "Ai"}
# "tweet": full chain (prompt1 → model → parser) for tweet
# "linkedin": full chain (prompt2 → model → parser) for LinkedIn post
# Both run in parallel (when supported); output is {"tweet": "...", "linkedin": "..."}
parallel_chain = RunnableParallel({
    "tweet": RunnableSequence(prompt1, model, parser),
    "linkedin": RunnableSequence(prompt2, model, parser),
})

# Invoke with topic; result is {"tweet": "...", "linkedin": "..."}
result = parallel_chain.invoke({"topic": "Ai"})

print(result)
