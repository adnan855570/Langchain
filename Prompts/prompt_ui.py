"""Streamlit UI for summarizing research papers with a chat model.

The app:
    - Loads a reusable ``PromptTemplate`` definition from ``template.json``.
    - Collects user choices for paper title, writing style, and summary length.
    - Pipes the filled prompt into a Hugging Face conversational model via LangChain.
    - Renders the generated summary directly in the Streamlit interface.
"""

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate, load_prompt

# Load the serialized prompt configuration created by ``prompt_generator.py``.
template = load_prompt("template.json")


load_dotenv()

# Identifier of the instruction-tuned model used for summaries.
model = "meta-llama/Llama-3.1-8B-Instruct"

llm = HuggingFaceEndpoint(
    repo_id=model,
    task="conversational",
    max_new_tokens=256,
    temperature=0.2,
)
chat_model = ChatHuggingFace(llm=llm)


st.header("Research Tool")

# UI controls for selecting the high-level parameters of the summary.
paper_input = st.selectbox(
    "Select Paper",
    options=[
        "GENI: A federated testbed for innovative network experiments",
        "GENI: A web server to identify gene set enrichments in tumor samples",
        "Measuring experiments in GENI",
    ],
    key="paper_input",
)
style_input = st.selectbox(
    "Select Style",
    options=["Formal", "Informal", "Technical", "Conversational"],
    key="style_input",
)
length_input = st.selectbox(
    "Select Length",
    options=["Short", "Medium", "Long"],
    key="length_input",
)

if st.button("Summarize"):
    # Combine the prompt template with the chat model into a simple chain.
    chain = template | chat_model
    result = chain.invoke(
        {
            "paper": paper_input,
            "style": style_input,
            "length": length_input,
        }
    )
    st.write(result.content)
