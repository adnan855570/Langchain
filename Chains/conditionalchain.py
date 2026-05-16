"""
Conditional Chain — Branching Based on Classification
======================================================

Demonstrates dynamic routing: classify input sentiment, then run one of two
response chains based on the result. Uses RunnableBranch for if/else logic
and RunnablePassthrough to preserve input across steps.

Architecture:  feedback → [classify] → sentiment
              feedback + sentiment → [branch: positive → prompt2 | negative → prompt3] → response
"""

# -----------------------------------------------------------------------------
# Dependencies
# -----------------------------------------------------------------------------
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

# -----------------------------------------------------------------------------
# Model Configuration
# -----------------------------------------------------------------------------
model1 = "meta-llama/Meta-Llama-3-8B-Instruct"

llm = HuggingFaceEndpoint(
    repo_id=model1,
    task="conversational",
    max_new_tokens=500,
    temperature=0.2,
)
chat_model1 = ChatHuggingFace(llm=llm)

# -----------------------------------------------------------------------------
# Output Parsers
# -----------------------------------------------------------------------------
# StrOutputParser: for extracting plain text from chat model responses
parser = StrOutputParser()

# -----------------------------------------------------------------------------
# Pydantic Schema for Structured Classification Output
# -----------------------------------------------------------------------------
# Feedback: constrains LLM output to a valid sentiment value. PydanticOutputParser
# instructs the LLM to return JSON matching this schema, then parses it.
class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description='The sentiment of the feedback')

parser2 = PydanticOutputParser(pydantic_object=Feedback)

# -----------------------------------------------------------------------------
# Classification Prompt — Produces Structured Sentiment
# -----------------------------------------------------------------------------
# format_instruction: injected by parser2 to tell the LLM the expected JSON format
prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text into positive or negative \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction': parser2.get_format_instructions()}
)

# Classification chain: prompt → LLM → PydanticOutputParser → Feedback instance
classify_chain = prompt1 | chat_model1 | parser2

# -----------------------------------------------------------------------------
# Response Prompts — One per Sentiment
# -----------------------------------------------------------------------------
prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)

# -----------------------------------------------------------------------------
# Branch Chain — Route Based on Sentiment
# -----------------------------------------------------------------------------
# RunnableBranch: (condition, runnable) pairs. First matching condition wins.
# Conditions are callables receiving the current input; they must return bool.
# Default (last arg): runnable when no condition matches.
branch_chain = RunnableBranch(
    (lambda x: x["sentiment_result"].sentiment == "positive", prompt2 | chat_model1 | parser),
    (lambda x: x["sentiment_result"].sentiment == "negative", prompt3 | chat_model1 | parser),
    RunnableLambda(lambda x: "No response needed")  # Fallback if sentiment is neither
)

# -----------------------------------------------------------------------------
# Full Chain — Preserve Input and Merge Classification
# -----------------------------------------------------------------------------
# RunnablePassthrough.assign: passes input through and adds new keys from runnables.
# Result: {"feedback": "...", "sentiment_result": Feedback(...)}
# Branch needs both: feedback for prompts, sentiment_result for routing.
full_chain = RunnablePassthrough.assign(sentiment_result=classify_chain) | branch_chain

# -----------------------------------------------------------------------------
# Execution
# -----------------------------------------------------------------------------
result = full_chain.invoke({"feedback": "The product is terrible!"})
print(result)
