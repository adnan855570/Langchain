"""
Anthropic Claude Chat Model

Uses Claude (Anthropic's LLM) via the ChatAnthropic interface. Requires
ANTHROPIC_API_KEY in your .env file. Claude excels at reasoning, coding,
and following complex instructions.
"""

from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

# claude-3-5-sonnet balances quality and speed; use claude-3-opus for complex tasks
model = ChatAnthropic(model='claude-3-5-sonnet-20241022')

# invoke() sends a message and returns an AIMessage with .content
result = model.invoke('What is the capital of Pakistan')

print(result.content)