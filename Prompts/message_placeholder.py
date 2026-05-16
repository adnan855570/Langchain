"""Example of using ``MessagesPlaceholder`` to inject prior chat history.

This script:
    - Defines a chat prompt template with a system message, a history slot,
      and the latest human query.
    - Loads a simple text-based chat history from ``chat_history.txt``.
    - Renders the final prompt by filling in the history and user query.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Define the chat template: a system instruction, then past turns, then the new query.
chat_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful customer support expert."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{query}"),
    ]
)

# Load previous turns from disk so they can be injected into the placeholder.
chat_history = []
try:
    with open("chat_history.txt", "r", encoding="utf-8") as f:
        # Each non-empty line is treated as a separate turn in the history.
        chat_history.extend(line.strip() for line in f if line.strip())
except FileNotFoundError:
    # If no history file exists yet, continue with an empty history.
    chat_history = []

# Generate the fully formatted prompt, including history and the latest user query.
prompt = chat_template.invoke(
    {"chat_history": chat_history, "query": "Where is my refund?"}
)

print(prompt)