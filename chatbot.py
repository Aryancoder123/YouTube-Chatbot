from langchain_google_genai import GoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = GoogleGenerativeAI(model="gemini-2.5-flash")

chat_history = [
    SystemMessage(content="You are a helpful assistant.")
]

while True:
    user_input = input("You: ")

    chat_history.append(HumanMessage(content=user_input))

    if user_input == "exit":
        break

    response = model.invoke(chat_history)
    chat_history.append(AIMessage(content = response))
    print("AI: ",response)

print(chat_history)