from langchain_core.prompts import PromptTemplate, load_prompt
from langchain.chat_models import init_chat_model
from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

model = GoogleGenerativeAI(model="gemini-2.5-flash")

st.header("Research Paper Summarizer")

paper_input = st.selectbox("Select a research paper",["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"])

style_input = st.selectbox("select explaination style",["simple","mathematical","technical","code-oriented"])

length_input = st.selectbox("select explaination length",["short","medium","long"])

template = load_prompt("prompt_template.json")

if st.button('Summarize'):
    chain = template | model

    result = chain.invoke({
        'paper_input': paper_input,
        'style_input': style_input,
        'length_input': length_input
    })

    st.write(result)

