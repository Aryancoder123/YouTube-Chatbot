from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import GoogleGenerativeAI
from langchain.agents import create_react_agent,AgentExecutor
from langchain import hub

import requests
from dotenv import load_dotenv


load_dotenv()

search_tool = DuckDuckGoSearchRun()

@tool
def get_weather_data(city:str)->str:
    """This tools fetches the current weather data for a give city."""
    url = f'http://api.weatherstack.com/current?access_key=23b330a8d415fce0e53c6876e4784c46&query={city}'  

    response = requests.get(url)

    return response.json()

prompt = hub.pull('hwchase17/react')

llm = GoogleGenerativeAI(model="gemini-2.5-flash")

agent = create_react_agent(
    llm = llm,
    tools=[search_tool, get_weather_data],
    prompt=prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool, get_weather_data],
    verbose=True
)

response = agent_executor.invoke({"input":"What is the capital of India, and what is its weather now?"})
print(response['output'])



