from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser 
from dotenv import load_dotenv

load_dotenv()

llm = GoogleGenerativeAI(model="gemini-2.5-flash")

prompt = PromptTemplate(
    template="Answer the following {question} from the following text\n : {text}",
    input_variables=["question","text"]
)

parser = StrOutputParser()

url = "https://www.amazon.in/Redmi-Pad-Pro-Snapdragon-10000mAh/dp/B0D9VPF2ZS/?_encoding=UTF8&pd_rd_w=vtypr&content-id=amzn1.sym.902e26da-ad60-447c-87da-2796292d4524%3Aamzn1.symc.fc11ad14-99c1-406b-aa77-051d0ba1aade&pf_rd_p=902e26da-ad60-447c-87da-2796292d4524&pf_rd_r=RQNRVAHHM5DPZG46G9M4&pd_rd_wg=gZ7GP&pd_rd_r=81267aa5-96d5-47ea-81a5-8ce163a7b39f&ref_=pd_hp_d_atf_ci_mcx_mr_ca_hp_atf_d&th=1"

loader = WebBaseLoader(url)

docs = loader.load()

chain = prompt | llm | parser

print(chain.invoke({"question":"which product are we talking about?", 
                    "text": docs[0].page_content}))

# print(len(docs))


