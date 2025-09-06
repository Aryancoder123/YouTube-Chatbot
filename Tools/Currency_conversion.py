from langchain_core.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import requests
from dotenv import load_dotenv
import json

load_dotenv()

@tool
def get_conversion_factor(base_currency:str, target_currency:str)->float:
    """ This function fetches the currency conversion factor between a given base currency and a target currency"""
    url = f'https://v6.exchangerate-api.com/v6/3de80c0c32ba8b0ad6ca5c89/pair/{base_currency}/{target_currency}'

    response = requests.get(url)
    return response.json()

@tool
def convert(base_currency_value:int,conversion_rate:float) -> float:
    """given a currency conversion rate this function calculates the target currency value from a given base currency value"""
    return base_currency_value * conversion_rate

# print(get_conversion_factor.invoke({"base_currency":"USD","target_currency":"INR"}))

# print(convert.invoke({"base_currency_value":10,"conversion_factor":88.1343}))


llm = init_chat_model("gemini-2.5-flash",model_provider="google_genai")
llm_with_tools = llm.bind_tools([convert, get_conversion_factor])

messages = [HumanMessage('What is the conversion factor between INR and USD, and based on that can you convert 10 usd to inr')]

# print(message)

while True:
    ai_message : AIMessage = llm_with_tools.invoke(messages)
    print(ai_message)
    messages.append(ai_message)

    # If no tool call -> final answer, break
    if not ai_message.tool_calls:
        print("FINAL:", ai_message.content)
        break

    # If tool call -> run tool and add ToolMessage
    for call in ai_message.tool_calls:
        if call["name"] == "get_conversion_factor":
            result = get_conversion_factor.invoke(call["args"])
        elif call["name"] == "convert":
            result = convert.invoke(call["args"])
        else:
            result = "Unknown tool"

        messages.append(
            ToolMessage(content=str(result), tool_call_id=call["id"])
        )
# ai_message = llm_with_tools.invoke(message)
# # print(ai_message)
# tool_message1 = get_conversion_factor.invoke(ai_message.tool_calls[0])
# # print(tool_message)

# conversion_rate = json.loads(tool_message1.content['conversion_rate'])

# message.append(tool_message1)






