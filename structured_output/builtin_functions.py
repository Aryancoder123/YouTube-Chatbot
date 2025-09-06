from pydantic import BaseModel,Field
from typing import Optional, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_cohere import ChatCohere
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

from langchain_community.llms import HuggingFaceHub

load_dotenv()

# from huggingface_hub import HfApi
# import os

# # Optional: Set manually if not using .env
# # os.environ["HUGGINGFACEHUB_API_TOKEN"] = "hf_xxxxxxx"

# api = HfApi()
# user = api.whoami()
# print(user)

import os
print("Token:", os.getenv("HUGGINGFACEHUB_API_TOKEN"))

class Reviewschemas(BaseModel):
    key_themes: list[str] = Field(description="Write down all the key themes present in the review.")
    summary: str = Field(description="Write a brief summary of th review.")
    sentiment: Literal["positive","negative"] = Field(description="return the sentiment of the review.")

    pros: Optional[list[str]] = Field(default=None, description="return the list of all the pros from the review.")
    cons: Optional[list[str]] = Field(default=None,description="return the list of all the cons from the review.")
    name: str = Field(default=None, description="write the name of the review.")

llm = HuggingFaceEndpoint(
    repo_id= "google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(
    llm=llm
)

parser = PydanticOutputParser(pydantic_object=Reviewschemas)
 
print("Model loaded")

# structured_model = model.with_structured_output(Reviewschemas)
print("structure done!")

template = PromptTemplate(
    template="""
I’ve been using this product for a few weeks now, and overall, it’s been a great experience. The build quality feels solid, and the design is sleek and modern, making it a nice addition to my daily routine. Performance-wise, it delivers exactly as promised — smooth, reliable, and surprisingly fast for its price range. I also appreciate the ease of setup and user-friendly interface, which made it convenient to start using right out of the box.

That said, there are a few areas that could be improved. The battery life, while decent, doesn’t quite match up to some competitors, and the customer support response time could be quicker. Also, a couple of extra customization options would make it even more versatile.\n 
{format_instructions}
    """,
    partial_variables={'format_instructions':parser.get_format_instructions()}
)

prompt = template.invoke({})

print(prompt)

result = model.invoke(prompt)
print(result)
fin_content = parser.parse(result.content)

print("invoking done!!")

print(fin_content)



# print(result)

