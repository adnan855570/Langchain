"""Basic example of a ``ChatPromptTemplate`` with format variables.

The template:
    - Accepts ``domain`` (area of expertise) and ``topic`` (subject to explain).
    - Produces a system + human message pair ready to be sent to a chat model.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

# Define the chat template with named variables that will be filled at runtime.
chat_template = ChatPromptTemplate(
    [
        ("system", "You are a helpful {domain} expert"),
        ("human", "Explain in simple terms, what is the {topic}"),
    ]
)

# Instantiate the prompt for a concrete domain/topic combination.
prompt = chat_template.invoke({"domain": "Frontend Developer", "topic": "React"})

print(prompt)