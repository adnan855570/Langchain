"""
RunnablePassthrough - Forward Input to Multiple Branches

Passes the same input to multiple parallel chains. Here: generate a joke, then
use that joke in one branch (passthrough) and as input to a summary chain in another.
"""

# HuggingFaceEndpoint: cloud LLM via HF Inference API
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
# PromptTemplate: parameterized prompts with {variable} placeholders
from langchain_core.prompts import PromptTemplate
# load_dotenv: loads API keys from .env file
from dotenv import load_dotenv
# StrOutputParser: extracts plain text from LLM's AIMessage
from langchain_core.output_parsers import StrOutputParser
# RunnablePassthrough: forwards input; RunnableParallel: runs branches; RunnableLambda: custom fn
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

# Load HUGGINGFACEHUB_API_TOKEN and other env vars from .env
load_dotenv()

# -----------------------------------------------------------------------------
# Prompt Templates
# -----------------------------------------------------------------------------
# First prompt: generates a joke given a topic
prompt1 = PromptTemplate(
    template="Make joke about {topic}?",
    input_variables=["topic"],
)

# Second prompt: summarizes text; {joke} receives the joke string from previous step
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
# Chain 1: Joke Generator
# -----------------------------------------------------------------------------
# Sequential: topic → prompt1 → LLM → parser → joke string
joke_chain = RunnableSequence(prompt1, model, parser)

# -----------------------------------------------------------------------------
# Chain 2: Parallel with Passthrough
# -----------------------------------------------------------------------------
# RunnableParallel: both branches receive the SAME input (the joke string from joke_chain)
# "joke": RunnablePassthrough() — forwards the joke string unchanged
# "summary": Lambda wraps string as {"joke": x} so prompt2 gets the right format, then summarize
# Output: {"joke": "...", "summary": "..."}
parallel_chain = RunnableParallel({
    "joke": RunnablePassthrough(),
    "summary": RunnableSequence(
        RunnableLambda(lambda x: {"joke": x}),
        prompt2,
        model,
        parser,
    ),
})

# -----------------------------------------------------------------------------
# Final Chain: Joke → Parallel (joke + summary)
# -----------------------------------------------------------------------------
# joke_chain produces a string; parallel_chain receives it and produces both joke and summary
final_chain = RunnableSequence(joke_chain, parallel_chain)

# Invoke with topic; result is {"joke": "...", "summary": "..."}
result = final_chain.invoke({"topic": "Ai"})

print(result)
