"""
Hugging Face Chat Model - API (Inference Endpoints)

Uses Hugging Face Inference API to run models in the cloud. Requires
HUGGINGFACEHUB_API_TOKEN in .env. No local GPU needed - good for small models
like TinyLlama. Enable providers at: https://hf.co/settings/inference-providers
"""

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

# HuggingFaceEndpoint connects to HF Inference API; use a Chat model (not base)
llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)

# ChatHuggingFace wraps the endpoint for LangChain's chat interface
model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of Pakistan")

print(result.content)