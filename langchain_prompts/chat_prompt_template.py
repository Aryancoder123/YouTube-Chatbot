from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

template = ChatPromptTemplate([
    ('system',"you are a helpful AI bot. your name is {name}"),
    ('human', "Hello, tell me something great about this {topic}")
])

prompt = template.invoke({'name':'chitthi','topic':"AI in future"})

print(prompt)