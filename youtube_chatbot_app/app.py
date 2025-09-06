from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

video_id = "IDFPJSZq8UM"

try:
    transcript_list = YouTubeTranscriptApi().fetch(video_id).to_raw_data()
    # print(transcript_list)
    full_transcript = " ".join(parts['text'] for parts in transcript_list)
    # print(full_transcript)

except TranscriptsDisabled:
    print("No caption is available for this video!")

splitter = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks = splitter.create_documents([full_transcript])

# print(len(chunks))

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_store = FAISS.from_documents(chunks,embeddings)

index = vector_store.index_to_docstore_id[0]
# print(vector_store.get_by_ids([index]))

retriever = vector_store.as_retriever(search_type="similarity",search_kwargs={'k':4})

# print(retriever)
# query = "which conflict are we talking about in this video?"
# print(retriever.invoke(query))

llm = GoogleGenerativeAI(model="gemini-2.5-flash")

prompt = PromptTemplate(
    template="""
        You are a helpful assistant.
        Answer only from the provided transcript context.
        if the context is insufficient, just answer "I don't know."
        Context: {context}

        Question: {question}
""",
input_variables=["context","question"]
)

# question = "which conflict are we talking about in this video?"
# relevant_docs = retriever.invoke(question)

# context = "\n\n".join([doc.page_content for doc in relevant_docs])
# # print(context)

# final_prompt = prompt.invoke({'context':context, 'question':question})
# # print(final_prompt)

# answer = llm.invoke(final_prompt)
# print(answer)

def format_docs(relevant_docs):
    return "\n\n".join([doc.page_content for doc in relevant_docs])

parallel_chain = RunnableParallel(
    {
        "context": retriever | RunnableLambda(format_docs),
        "question":RunnablePassthrough()
    }
)
# print(parallel_chain.invoke("tell me the key summary of this video?"))

parser = StrOutputParser()

main_chain = parallel_chain | prompt | llm | parser
print(main_chain.invoke("tell me the short key summary of this video?"))
