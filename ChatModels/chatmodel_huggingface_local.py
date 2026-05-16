"""
Hugging Face Chat Model - Local (GPU/CPU)

Runs models locally using transformers - no API key needed. Requires a GPU for
reasonable speed with larger models. First run downloads the model to HF cache.
"""

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os

# Optional: set custom cache directory for downloaded models
os.environ['HF_HOME'] = 'D:/huggingface_cache'

# HuggingFacePipeline loads the model into memory; TinyLlama is small (~1.1B params)
llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100
    )
)
model = ChatHuggingFace(llm=llm)

result = model.invoke("What is the capital of Pakistan")

print(result.content)