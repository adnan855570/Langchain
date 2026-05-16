# Import DirectoryLoader to load multiple files from a folder, and PyPDFLoader for PDF parsing
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

# Create a DirectoryLoader that scans a folder and loads all matching files with the specified loader
loader = DirectoryLoader(
    path="langchain-document-loaders/books",  # Directory to scan for files
    glob="*.pdf",                             # File pattern to match (e.g., all PDF files)
    loader_cls=PyPDFLoader,                   # Loader class to use for each matched file
)

# Load all matching files; each file's content is converted to Document objects and combined into one list
docs = loader.load()

# Print the text content of the first document (from the first PDF page found)
print(docs[0].page_content)

# Print the metadata of the first document (e.g., source file path, page number)
print(docs[0].metadata)