"""Minimal example of invoking a chat model with LangChain messages.

This script:
    - Loads environment variables (for example, the Hugging Face API key) from ``.env``.
    - Instantiates a Hugging Face Inference endpoint for a conversational model.
    - Wraps the endpoint with ``ChatHuggingFace`` so it accepts a list of messages.
    - Sends a short system + human message history and prints the assistant reply.
"""

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

# Base LLM from Hugging Face Inference.
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.2-1B-Instruct",
    task="conversational",  # model is exposed via the conversational task
    max_new_tokens=256,
    temperature=0.2,
)

# Chat wrapper so we can pass a list of messages instead of a single string.
chat_model = ChatHuggingFace(llm=llm)

# Simple, hard-coded conversation: system instruction + one user question.
messages = [
    SystemMessage(
        content="You are a helpful assistant.",
    ),
    HumanMessage(content="Tell me about the LangChain framework."),
]

result = chat_model.invoke(messages)

messages.append(AIMessage(content=result.content))

print(result.content)