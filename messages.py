from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

messages = [
    SystemMessage(content="You are a helpful assistant!"),
    HumanMessage(content="What is your name?")
]
print(messages)

model = GoogleGenerativeAI(model="gemini-2.5-flash")

model.invoke(messages)