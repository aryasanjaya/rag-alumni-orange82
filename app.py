import streamlit as st
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
import os

# Konfigurasi halaman
st.set_page_config(page_title="RAG Alumni Orange '82", page_icon="🎓")
st.title("Sistem Pencarian Data & Kisah Alumni 🎓")

# Mengambil API Key dari secrets Streamlit nanti
os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]

@st.cache_resource
def init_rag_pipeline():
    # 1. Load Dokumen dari folder 'data'
    loader = PyPDFDirectoryLoader("data/")
    docs = loader.load()
    
    # 2. Pemotongan Teks (Chunking)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    
    # 3. Embedding & Vector Store (FAISS)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = FAISS.from_documents(splits, embeddings)
    retriever = vectorstore.as_retriever()
    
    # 4. Setup LLM (Gemini)
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)
    
    # 5. Prompting
    system_prompt = (
        "Anda adalah asisten AI yang membantu mencari informasi mengenai alumni. "
        "Gunakan konteks berikut untuk menjawab pertanyaan. Jika tidak tahu, katakan tidak tahu. "
        "Konteks:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain

# Inisialisasi pipeline
with st.spinner("Membangun basis data alumni..."):
    rag_chain = init_rag_pipeline()

# UI Chatbot
user_query = st.text_input("Tanyakan sesuatu (misal: 'Siapa saja yang dulu di kelas 3-1?' atau 'Apa kenangan tentang guru Matematika?'):")

if user_query:
    with st.spinner("Mencari jawaban..."):
        response = rag_chain.invoke({"input": user_query})
        st.write("**Jawaban:**")
        st.write(response["answer"])