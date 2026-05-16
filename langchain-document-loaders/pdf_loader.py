# Import the PyPDFLoader class for loading PDF files into LangChain documents
from langchain_community.document_loaders import PyPDFLoader

# Create a PyPDFLoader instance with the path to the PDF file
loader = PyPDFLoader("langchain-document-loaders/Untitled document.pdf")

# Load the PDF and split it into Document objects (one per page); returns a list of Documents
docs = loader.load()

# Print the text content extracted from the first page of the PDF
print(docs[0].page_content)

# Print the metadata of the first document (e.g., source file path, page number)
print(docs[0].metadata)

