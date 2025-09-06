from pydantic import BaseModel,Field
from typing import Optional, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_cohere import ChatCohere
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id= "google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(
    llm=llm
)

prompt1 = PromptTemplate(
    template="""give me a detailed report on this {topic}    
    """,
    input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="""give me a 5 pointer summary on this {text}    
    """,
    input_variables=["text"]
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

print(chain.invoke({"topic": "grok llm"}))
