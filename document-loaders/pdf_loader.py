from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv

# load_dotenv()

loader = PyPDFLoader('document-loaders/Indian_That_is_Bharat.pdf')

docs = loader.load()

print(len(docs))

print(docs[11].page_content)
print(docs[11].metadata)