from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

documents = [
    Document(page_content="This is the first document.", metadata={"id": 1, "topic": "intro"}),
    Document(page_content="Second document talks about AI.", metadata={"id": 2, "topic": "ai"}),
    Document(page_content="The third document covers data science.", metadata={"id": 3, "topic": "data-science"}),
    Document(page_content="Fourth doc is about machine learning.", metadata={"id": 4, "topic": "machine-learning"}),
    Document(page_content="Fifth and final document covers conclusion.", metadata={"id": 5, "topic": "conclusion"})
]

random_container_name = documents  # Store all documents in another variable (random name)


embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    embedding_function=embedding,
    documents=documents,
    collection_name=random_container_name,
    persist_directory="langchain-chromadb/chroma_db"
)

vectorstore.add_documents(documents)

vectorstore.get(include=["documents", "metadatas", "embeddings"])

vectorstore.similarity_search("What is the topic of the second document?", k=2)

vectorstore.similarity_search_with_score("What is the topic of the second document?", k=2)

vectorstore.similarity_search_with_score(query="", filter={"topic": "ai"})

updated_documents = Document(page_content="The second document is about AI.", metadata={"id": 2, "topic": "ai"})

vectorstore.get(include=["documents", "metadatas", "embeddings"])
