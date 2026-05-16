"""
PDF Reader — Ask Questions About a PDF Using a HuggingFace LLM
===============================================================

Loads a PDF file, extracts its text, and lets you ask a question about its
content. Uses HuggingFaceEndpoint (raw LLM, not ChatModel) with LCEL.

Architecture:  PDF → PyPDFLoader → pages → text
               text + question → PromptTemplate → LLM → StrOutputParser → answer
"""

# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------
# HuggingFaceEndpoint: raw LLM interface (completion-style, not chat-style)
from langchain_huggingface import HuggingFaceEndpoint

# PromptTemplate: parameterized prompt with {variable} placeholders
from langchain_core.prompts import PromptTemplate

# load_dotenv: reads .env file so HUGGINGFACEHUB_API_TOKEN is available
from dotenv import load_dotenv

# StrOutputParser: extracts plain text string from LLM response
from langchain_core.output_parsers import StrOutputParser

# PyPDFLoader: reads a PDF file and splits it into one Document per page
from langchain_community.document_loaders import PyPDFLoader

# RunnablePassthrough: forwards input unchanged; useful for composing chains
from langchain_core.runnables import RunnablePassthrough

# -----------------------------------------------------------------------------
# Environment Setup
# -----------------------------------------------------------------------------
# Loads HUGGINGFACEHUB_API_TOKEN (and any other secrets) from the .env file
load_dotenv()

# -----------------------------------------------------------------------------
# PDF Loading
# -----------------------------------------------------------------------------
# Path to the PDF file — change this to your own PDF
pdf_path = "d:/langchain/Runnables/sample.pdf"

# PyPDFLoader reads the PDF and returns a list of Document objects (one per page)
loader = PyPDFLoader(pdf_path)

# .load() triggers the actual file read and text extraction
pages = loader.load()

# Combine all page texts into a single string, separated by newlines.
# Each Document has a .page_content attribute holding the extracted text.
full_text = "\n".join([page.page_content for page in pages])

# Show how many pages were loaded (sanity check)
print(f"Loaded {len(pages)} page(s) from the PDF.\n")

# -----------------------------------------------------------------------------
# LLM Configuration (raw LLM, not ChatModel)
# -----------------------------------------------------------------------------
# Model repo on Hugging Face Hub
model = "meta-llama/Meta-Llama-3-8B-Instruct"

# HuggingFaceEndpoint: completion-style API; takes string, returns string
llm = HuggingFaceEndpoint(
    repo_id=model,           # Model repo on Hugging Face Hub
    task="text-generation",  # Completion-style text generation (not conversational)
    max_new_tokens=512,     # Max tokens the model will generate in its response
    temperature=0.3,        # Low temperature = more focused, less random output
)

# -----------------------------------------------------------------------------
# Prompt Template
# -----------------------------------------------------------------------------
# The prompt injects the full PDF text as context and asks the user's question.
# {context} = the extracted PDF text, {question} = the user's query.
prompt = PromptTemplate(
    template=(
        "Below is the content of a PDF document.\n\n"
        "--- DOCUMENT START ---\n"
        "{context}\n"
        "--- DOCUMENT END ---\n\n"
        "Based on the above document, answer the following question:\n"
        "{question}"
    ),
    input_variables=["context", "question"],
)

# -----------------------------------------------------------------------------
# Output Parser
# -----------------------------------------------------------------------------
# Converts the raw LLM output into a clean string
parser = StrOutputParser()

# -----------------------------------------------------------------------------
# Chain Construction (LCEL)
# -----------------------------------------------------------------------------
# RunnablePassthrough.assign(context=...) passes the input dict through and adds
# a "context" key with the PDF text. This way we only need to provide "question"
# at invoke time — the context is injected automatically.
# Flow: input {"question": "..."} → assign context → prompt → llm → parser → answer
chain = (
    RunnablePassthrough.assign(context=lambda x: full_text)
    | prompt
    | llm
    | parser
)

# -----------------------------------------------------------------------------
# Execution
# -----------------------------------------------------------------------------
# The question to ask about the PDF content
question = "What is this document about? Summarize it briefly."

# Invoke the chain; result is the answer string
result = chain.invoke({"question": question})
print(result)
