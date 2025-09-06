from pydantic import BaseModel,Field
from typing import Optional, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_cohere import ChatCohere
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain.schema.runnable import RunnableParallel

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id= "google/gemma-2-2b-it",
    task="text-generation"
)

model = ChatHuggingFace(
    llm=llm
)

llm2 = HuggingFaceEndpoint(
    repo_id= "Qwen/Qwen3-Coder-480B-A35B-Instruct",
    task="text-generation"
)

model2 = ChatHuggingFace(
    llm=llm2
)

prompt1 = PromptTemplate(
    template="""generate short notes from the following {text}""",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="""
generate a set of questions and answers on the following {text}
""",
input_variables=['text']
)

prompt3 = PromptTemplate(
    template="""
    merge the following notes and quiz in a single document\n
    notes -> {notes}
    quiz -> {quiz}
""",
input_variables=['notes', 'quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    "quiz": prompt2 | model | parser
})

merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain

text = """
In this aspect, the Stable Diffusion model excels at translating textual descriptions into visually coherent images. It leverages the learned patterns from its training data to create images that align with the provided text prompts.
 Applications of this capability include content creation, where users can describe a scene or concept in text, and the model generates an image based on that description.
Additionally, developers can leverage the Stable Diffusion API to integrate text-to-image generation into their applications, enabling programmatic creation of images from textual prompts.
This compelling functionality allows users to input an image and provide a textual prompt to guide the modification process. The model then combines the visual information from the image with the contextual cues from the text to produce a modified version of the input image.
Use cases for this feature range from creative design to image enhancement, where users can specify desired changes or adjustments through both text and visual input.
"""

print(chain.invoke({'text':text}))