"""
RunnableLambda - Run Custom Python Functions in a Chain

Wraps any Python function so it can be used as a step in an LCEL chain. Here we
generate a joke and simultaneously compute its word count using RunnableLambda.
"""

# HuggingFaceEndpoint: cloud LLM via HF Inference API
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
# PromptTemplate: parameterized prompts with {variable} placeholders
from langchain_core.prompts import PromptTemplate
# load_dotenv: loads API keys from .env file
from dotenv import load_dotenv
# StrOutputParser: extracts plain text from LLM's AIMessage
from langchain_core.output_parsers import StrOutputParser
# RunnablePassthrough: forwards input; RunnableLambda: wraps a function
from langchain_core.runnables import RunnablePassthrough, RunnableSequence, RunnableParallel, RunnableLambda

# Load HUGGINGFACEHUB_API_TOKEN and other env vars from .env
load_dotenv()

# -----------------------------------------------------------------------------
# Custom Function
# -----------------------------------------------------------------------------
# Plain Python function that counts words in a string
# RunnableLambda will call this with the chain's input (the joke text)
def word_count(text):
    return len(text.split())

# -----------------------------------------------------------------------------
# Prompt Template
# -----------------------------------------------------------------------------
# Single placeholder: {topic} will be filled with the input topic
prompt1 = PromptTemplate(
    template="Generate a joke about {topic}?",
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
# Chain 1: Joke Generator
# -----------------------------------------------------------------------------
# Sequential: topic → prompt1 → LLM → parser → joke string
joke_generator = RunnableSequence(prompt1, model, parser)

# -----------------------------------------------------------------------------
# Chain 2: Parallel Processing
# -----------------------------------------------------------------------------
# RunnableParallel: runs multiple runnables with the SAME input, outputs a dict
# Input to this chain is the joke string (from joke_generator)
# "joke": RunnablePassthrough() — forwards the input unchanged (the joke)
# "word_count": RunnableLambda(word_count) — calls word_count(joke) and returns result
parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "word_count": RunnableLambda(word_count),
})

# -----------------------------------------------------------------------------
# Final Chain: Joke → Parallel (joke + word count)
# -----------------------------------------------------------------------------
# joke_generator produces a string; parallel_chain receives it and produces both joke and count
final_chain = RunnableSequence(joke_generator, parallel_chain)

# Invoke with topic; result is {"joke": "...", "word_count": N}
result = final_chain.invoke({"topic": "Ai"})

# Print both outputs
print(f"Joke: {result['joke']}\nWord count: {result['word_count']}")
