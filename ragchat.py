import pdfplumber
import streamlit as st
from langchain_classic.chains.summarize.map_reduce_prompt import prompt_template
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

#add your API key
OPENAI_API_KEY = 'sk-XXXXXX'
st.header('RagChat Bot')

with st.sidebar:
    st.title('your documents')
    file = st.file_uploader('Choose a file',type='pdf')


if file is not None:
    with pdfplumber.open(file) as pdf:
        text=""
        for page in pdf.pages:
            text = text + page.extract_text() +'\n'
    #st.write(text)


    #split into chunks
    text_split = RecursiveCharacterTextSplitter(
        separators=["\n\n","\n",". "," ",""],
        chunk_size=1000,
        chunk_overlap=200)

    chunks =  text_split.split_text(text)
    #st.write(chunks)

    #genrating embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key = OPENAI_API_KEY
    )

    #storing embeddings in VectorDB
    vectors = FAISS.from_texts(chunks,embeddings)

    user_query = st.text_area("Enter your query",value="",height=200)


    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    retriever = vectors.as_retriever(
        search_type='mmr',#search technique
        search_kwargs={"k":4} #return number of results
    )

    # define the LLM and prompts
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=1000,
        openai_api_key=OPENAI_API_KEY
    )
    # provide the prompts
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details, numbers, and explanations to give a thorough response.\n"
         "3. If the context mentions related information, include it to give fuller picture.\n"
         "4. Only use information from the provided context - do not use outside knowledge.\n"
         "5. Summarize long information, ideally in bullets where needed\n"
         "6. If the information is not in the context, say so politely.\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])

    chain =  (
        {"context":retriever | format_docs ,"question":RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    if user_query:
        response = chain.invoke(user_query)
        st.write(response)


