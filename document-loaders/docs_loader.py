from langchain_google_genai import GoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = GoogleGenerativeAI(model="gemini-2.5-flash")

prompt = PromptTemplate(
    template="Write a short summary of the the following text: {text}",
    input_variables=["text"]
)

parser = StrOutputParser()

loader = TextLoader("document-loaders/sample.txt")

docs = loader.load()

print(type(docs))

print(len(docs))

print(docs[0].page_content)

chain = prompt | llm | parser

print(chain.invoke({"text":docs[0].page_content}))