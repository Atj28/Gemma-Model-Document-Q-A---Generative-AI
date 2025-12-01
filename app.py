
import os # path: app.py
import streamlit as st # UI library
from dotenv import load_dotenv # Load environment variables
load_dotenv() # Load .env file

from langchain_groq import ChatGroq # Groq LLM wrapper

from langchain_text_splitters import RecursiveCharacterTextSplitter # Text splitting
from langchain_classic.chains.combine_documents import create_stuff_documents_chain # Combine docs
from langchain_classic.chains.retrieval import create_retrieval_chain   # Retrieval chain
from langchain_core.prompts import ChatPromptTemplate # Prompt templates
from langchain_community.vectorstores import FAISS # Vector store DB

from langchain_community.document_loaders import PyPDFDirectoryLoader # PDF loader
from langchain_google_genai import GoogleGenerativeAIEmbeddings  # Embeddings model

## load the groq and google api key from environment variable
groq_api_key = os.getenv("GROK_API_KEY")
os.environ['GOOGLE_API_KEY'] = os.getenv("GOOGLE_API_KEY")

st.title("Gemma Model Document Q&A with Groq LLM and Google Embeddings")

llm = ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=groq_api_key)

prompt=ChatPromptTemplate.from_template(
    """ Answer the question based on the provided context only.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    <context>
    {context}
    <context>
    Questions: {input}    
    """
)

def vector_embedding():

    if 'vectors' not in st.session_state:
        st.session_state.embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        st.session_state.loader = PyPDFDirectoryLoader("pdf/") ## data ingestion step
        st.session_state.docs=st.session_state.loader.load() # load all pdfs in the pdf directory
        st.session_state.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)# text splitting
        st.session_state.final_documents = st.session_state.text_splitter.split_documents(st.session_state.docs) # split the documents into chunks
        st.session_state.vectors = FAISS.from_documents(st.session_state.final_documents, st.session_state.embeddings) # create vectorstore from documents

prompt1 = st.text_input("Enter your question from the documents:")

if st.button("Creating Vector Embeddings from Documents"):
    with st.spinner("Processing..."):
        vector_embedding()
        st.write("Vector store DB is Created!")

import time

if prompt1:
    document_chain=create_stuff_documents_chain(llm, prompt)
    retriver=st.session_state.vectors.as_retriever()
    retrieval_chain =create_retrieval_chain(retriver, document_chain)

    start=time.process_time()
    response = retrieval_chain.invoke({'input': prompt1})
    st.write(response['answer'])
    end=time.process_time()

    st.write(f"Time taken to answer the question: {end - start} seconds")

    # with a streamlit expander to show the source documents
    with st.expander("Source Documents"):
        #find relavent chunks
        for i, doc in enumerate(response["context"]):
            st.write(doc.page_content)
            st.write("---") 

