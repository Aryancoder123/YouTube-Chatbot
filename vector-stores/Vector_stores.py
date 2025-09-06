from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
from langchain.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

doc1 = Document(page_content="Saiyaara is a average movie with good music",
                metadata={})
doc2 = Document(page_content="Housefull 5 is a terrible movie, good for nothing!",
                metadata={})
doc3 = Document(page_content="War 2 is below average with few good action packed sequences",
                metadata={})
doc4 = Document(page_content="Barelly ki barfi is a delightful movie with a unique storyline",
                metadata={})

docs = [doc1,doc2,doc3,doc4]

embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

vector_stores = Chroma(
    embedding_function=embeddings,
    persist_directory="my_chroma_db_store",
    collection_name="Sample"
)

# print(vector_stores.add_documents(docs))

# print(vector_stores.get(include=["documents","embeddings","metadatas"]))

# print(vector_stores.similarity_search(
#     query="which among these are the great movies to watch?",
#     k=2
#     ))