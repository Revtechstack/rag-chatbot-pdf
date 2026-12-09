import io
import os

import pdfplumber
import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# For openAI
#from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

#For Gemini AI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI


# Load the API key from the .env file
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

#Header / title shows at the page
st.header("RAG Chatbot: Chat with Your PDF Documents.")

if not GOOGLE_API_KEY:
    st.error("GOOGLE_API_KEY not found. Add it to your .env file and restart the app.")
    st.stop()

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions", type="pdf")


#paste new chuck of catching code from claude to here

# Cached: the PDF is read, chunked and embedded ONCE per file,
# not again on every question or button click.
@st.cache_resource(show_spinner="Reading and indexing your PDF...")
def build_vector_store(file_bytes: bytes):
    text = ""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            # extract_text() returns None for image-only pages, so guard it
            text += (page.extract_text() or "") + "\n"

    if not text.strip():
        return None

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_text(text)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key = GOOGLE_API_KEY,
    )
    return FAISS.from_texts(chunks, embeddings)

def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)


if file is not None:
    vector_store = build_vector_store(file.getvalue())

    if vector_store is None:
        st.warning("No readable text found in this PDF. It may be a scanned document.")
        st.stop()

    # mmr = pick relevant chunks that are also different from each other
    # k = how many chunks go to the LLM (8 helps with broad questions like "summarize")
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 20},
    )


    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        max_output_tokens=2000,
        google_api_key=GOOGLE_API_KEY,
        max_retries=5,
    )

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
        ("human", "{question}"),
    ])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # --- suggested questions + chat input ---
    suggestions = [
        "Summarize this document",
        "What are the key points?",
        "What are the main conclusions?",
    ]
    if "selected_question" not in st.session_state:
        st.session_state.selected_question = None

    st.caption("Try a suggested question, or type your own below:")
    cols = st.columns(len(suggestions))
    for col, q in zip(cols, suggestions):
        if col.button(q, use_container_width=True):
            st.session_state.selected_question = q

    typed = st.chat_input("Ask anything about your PDF...")
    user_question = typed or st.session_state.selected_question
    # --- end of suggested questions ---

    if user_question:
        st.session_state.selected_question = None  # reset so it doesn't repeat
        st.markdown(f"**You asked:** {user_question}")
        try:
            with st.spinner("Thinking..."):
                response = chain.invoke(user_question)
            # Escape $ so Streamlit doesn't treat text between two $ as a math formula
            st.markdown(response.replace("$", "\\$"))
        except Exception:
            st.warning("The AI service is busy or unavailable right now. Please try again in a moment.")


