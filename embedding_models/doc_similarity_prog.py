from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity  
import numpy

load_dotenv()

embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

documents=[
    "My name is Aryan Dhawan!",
    "I am a software engineer.",
    "I love coding and learning new technologies.",
    "Python is my favorite programming language.",
]

query = "what do you like to do?"

query_embeddings = embeddings.embed_query(query)

doc_embeddings = embeddings.embed_documents(documents)

similarity_scores = cosine_similarity([query_embeddings], doc_embeddings)[0]

index, score = sorted(list(enumerate(similarity_scores)),key=lambda x:x[1])[-1]

# print(str(similarity_scores))
print(documents[index])













