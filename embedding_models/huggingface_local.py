from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

# vector = embeddings.embed_query("My Name is Aryan Dhawan!")
documents=[
    "My name is Aryan Dhawan!",
    "I am a software engineer.",
    "I love coding and learning new technologies.",
    "Python is my favorite programming language.",
]
vector = embeddings.embed_documents(documents)

print(str(vector))