# Import the CSVLoader class from LangChain's community document loaders
from langchain_community.document_loaders import CSVLoader

# Create a CSVLoader instance, specifying the path to the CSV file to load
loader = CSVLoader(file_path="langchain-document-loaders/sample_data.csv")

# Load the CSV file and convert each row into a Document object; returns a list of Document objects
docs = loader.load()

# Print the text content of the first document (typically the first row of the CSV)
print(docs[0].page_content)

# Print the metadata of the first document (e.g., source file path, row number)
print(docs[0].metadata)
