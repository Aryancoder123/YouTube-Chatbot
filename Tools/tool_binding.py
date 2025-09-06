from langchain_core.tools import tool
from langchain_google_genai import GoogleGenerativeAI
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv

load_dotenv()


@tool
def multiply(a:int,b:int)->int:
    """given 2 numbers, multiply them to obtain result"""
    return a*b

# print(multiply.invoke({"a": 2, "b": 3}))

llm = init_chat_model("gemini-2.5-flash",model_provider="google_genai")
llm_with_tools = llm.bind_tools([multiply])

query = "Whats 3 multiplied by 7?"

print(llm_with_tools.invoke(query))
print(llm_with_tools.invoke(query).tool_calls)