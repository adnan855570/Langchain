"""Demonstrate LangChain's structured output using a ``TypedDict`` schema.

The script:
    - Connects to a Hugging Face conversational model via ``ChatHuggingFace``.
    - Defines a ``Review`` TypedDict describing the desired JSON-like structure.
    - Wraps the chat model with ``with_structured_output`` to enforce that schema.
    - Parses a free-form product review into structured fields (themes, summary, etc.).
"""

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional

load_dotenv()

# Identifier of the instruction-tuned model used for extracting structured data.
model = "meta-llama/Llama-3.1-8B-Instruct"

llm = HuggingFaceEndpoint(
    repo_id=model,
    task="conversational",
    max_new_tokens=256,
    temperature=0.2,
)
chat_model = ChatHuggingFace(llm=llm)


class Review(TypedDict):
    """Schema describing the structured representation of a product review."""

    # High-level topics present in the review text.
    key_themes: Annotated[
        list[str],
        "Write down all the key themes discussed in the review in a list",
    ]
    # One or two sentences that capture the overall review.
    summary: Annotated[str, "summary of review"]
    # Overall sentiment label, e.g. 'positive', 'negative', or 'mixed'.
    sentiment: Annotated[str, "sentiment of review"]
    # Optional list of positive aspects mentioned by the reviewer.
    pros: Annotated[Optional[list[str]], "Write down all the pros inside a list"]
    # Optional list of negative aspects mentioned by the reviewer.
    cons: Annotated[Optional[list[str]], "Write down all the cons inside a list"]


# Ask the model to return its answer as a ``Review`` object instead of raw text.
structured_model = chat_model.with_structured_output(Review)

review_text = """
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
"""

result = structured_model.invoke(review_text)

print(result)