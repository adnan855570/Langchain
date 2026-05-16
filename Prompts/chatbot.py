"""Simple command-line chatbot using a Hugging Face conversational model.

The script:
    - Loads environment variables (e.g. HF API key) from a ``.env`` file.
    - Keeps a running chat history using LangChain message objects.
    - Sends the full history to a Hugging Face Inference endpoint on each turn.
    - Stops when the user types ``exit`` and then prints the full conversation.
"""

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


load_dotenv()

# Identifier of the instruction-tuned chat model served via Hugging Face Inference.
model = "meta-llama/Llama-3.1-8B-Instruct"

# Conversation starts with a single system message to steer the assistant's behavior.
chathistory = [
    SystemMessage(
        content="You are a helpful assistant.",
    )
]


while True:
    user_input = input("You : ")
    chathistory.append(HumanMessage(content=user_input))

    # Allow the user to terminate the dialogue loop with a simple keyword.
    if user_input == "exit":
        break

    # Create a fresh client for the conversational task and query it with history.
    llm = HuggingFaceEndpoint(
        repo_id=model,
        task="conversational",
        max_new_tokens=256,
        temperature=0.2,
    )
    chat_model = ChatHuggingFace(llm=llm)
    result = chat_model.invoke(chathistory)

    chathistory.append(AIMessage(content=result.content))
    print(f"AI : {result.content}")

# Expose the raw message objects at the end for debugging or logging.
print(chathistory)