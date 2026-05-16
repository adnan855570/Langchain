# Import CharacterTextSplitter — splits text by a fixed character separator (e.g., newline, space, or custom)
from langchain_text_splitters import CharacterTextSplitter
# Import PyPDFLoader to load PDF files into LangChain Document objects
from langchain_community.document_loaders import PyPDFLoader

# Create loader and load the PDF; each page becomes a separate Document in the list
loader = PyPDFLoader("lanchain-text-splitters/Ai Engineering Building Applications wiht Foundation Models.pdf")
docs = loader.load()

# Create splitter: separator="" splits by every character; chunk_size/overlap control chunk length
# With separator="", effectively splits by character count (length-based splitting)
splitter = CharacterTextSplitter(chunk_size=10, chunk_overlap=2, separator="")

# Split Document objects (preserves metadata like source, page); returns list of Documents
chunks = splitter.split_documents(docs)

# Print the list of chunk Documents (each has page_content and metadata)
print(chunks)