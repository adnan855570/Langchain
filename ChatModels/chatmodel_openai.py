"""
OpenAI GPT Chat Model

Uses OpenAI's GPT models via the ChatOpenAI interface. Requires OPENAI_API_KEY
in your .env file. temperature controls randomness (0=deterministic, 2=max).
"""

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

# temperature=1.5 adds creativity; max_completion_tokens limits response length
model = ChatOpenAI(model='gpt-4', temperature=1.5, max_completion_tokens=10)

result = model.invoke("Write a 5 line poem on cricket")

print(result.content)