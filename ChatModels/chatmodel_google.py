"""
Google Gemini Chat Model

Uses Google's Gemini models via the ChatGoogleGenerativeAI interface. Requires
GOOGLE_API_KEY in your .env file. Gemini offers strong multimodal and long-context
capabilities with a generous free tier.
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# gemini-1.5-pro supports long context; gemini-1.5-flash is faster and cheaper
model = ChatGoogleGenerativeAI(model='gemini-1.5-pro')

result = model.invoke('What is the capital of Pakistan')

print(result.content)