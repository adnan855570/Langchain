"""Utility script to create and persist the summary prompt configuration.

Running this file:
    - Defines a ``PromptTemplate`` for summarizing research papers.
    - Specifies three input variables: ``paper``, ``style``, and ``length``.
    - Saves the serialized template to ``template.json`` so other modules can load it.
"""

from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    input_variables=["paper", "style", "length"],
    template=(
        "You are an advanced AI assistant tasked with summarizing research papers."
        "\n\nPaper Title:\n{paper}"
        "\n\nInstructions:"
        "\n- Provide a summary of the above paper."
        "\n- Write the summary in a {style} style."
        "\n- The length of the summary should be {length}."
        "\n- Focus on the main objective, methodology, findings, and significance of the paper."
        "\n- Make sure the language is clear and easy to understand."
        "\n- Avoid jargon unless necessary and explain any technical terms used."
    ),
)

# Persist the prompt configuration so it can be reused by the Streamlit UI.
template.save("template.json")
