"""
GigaCorp Customer Support RAG Agent (Groq edition)
----------------------------------------------------
A Streamlit chat app that answers customer questions using a local
FAQ knowledge base (RAG over FAISS) and remembers conversation context.
Uses Groq's free-tier hosted API for the LLM.

Run locally:
    streamlit run app.py
"""

import os
import re
from pathlib import Path

import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
APP_TITLE = "GigaCorp Customer Support"
FAQ_PATH = Path(__file__).parent / "data" / "gigacorp_faq.txt"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # free, local, no API key
LLM_MODEL = "llama-3.3-70b-versatile"  # free-tier Groq model
TOP_K = 4

st.set_page_config(page_title=APP_TITLE, page_icon="🛠️", layout="centered")

# --------------------------------------------------------------------------
# API KEY HANDLING
# --------------------------------------------------------------------------
def get_api_key() -> str:
    key = st.secrets.get("GROQ_API_KEY", None) if hasattr(st, "secrets") else None
    if not key:
        key = os.environ.get("GROQ_API_KEY", "")
    return key or ""


# --------------------------------------------------------------------------
# INGESTION: build the vector store from the FAQ file, with line-number
# metadata attached to every chunk so answers can cite "Section X, Line Y".
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Indexing knowledge base...")
def build_vectorstore(_cache_key: str):
    raw_text = FAQ_PATH.read_text(encoding="utf-8")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "],
        add_start_index=True,
    )
    chunks = splitter.create_documents([raw_text])

    docs = []
    for chunk in chunks:
        start_idx = chunk.metadata.get("start_index", 0)
        line_no = raw_text[:start_idx].count("\n") + 1

        preceding_text = raw_text[:start_idx]
        section_matches = list(re.finditer(r"SECTION (\d+): ([A-Z &]+)", preceding_text))
        if section_matches:
            last = section_matches[-1]
            section_label = f"Section {last.group(1)} ({last.group(2).title().strip()})"
        else:
            section_label = "Introduction"

        docs.append(
            Document(
                page_content=chunk.page_content,
                metadata={
                    "source": "gigacorp_faq.txt",
                    "section": section_label,
                    "line": line_no,
                },
            )
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore


def format_docs_for_context(docs) -> str:
    blocks = []
    for i, d in enumerate(docs, start=1):
        tag = f"[{i}] {d.metadata['source']} — {d.metadata['section']}, line {d.metadata['line']}"
        blocks.append(f"{tag}\n{d.page_content}")
    return "\n\n".join(blocks)


# --------------------------------------------------------------------------
# CHAIN: history-aware retrieval + cited answer generation
# --------------------------------------------------------------------------
CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",
         "Given the chat history and a follow-up user question, rewrite the "
         "follow-up into a standalone question that captures all needed context. "
         "If it is already standalone, return it unchanged. Return ONLY the question."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a helpful, friendly customer support agent for a company called GigaCorp. "
         "Answer the user's question using ONLY the information in the CONTEXT below. "
         "If the context doesn't contain the answer, say you don't have that information "
         "and suggest contacting support@gigacorp.example.com. "
         "After your answer, add a 'Sources:' line citing the bracketed reference "
         "number(s) you used, e.g. 'Sources: [1], [2]'. Be concise and conversational.\n\n"
         "CONTEXT:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


def build_chain(api_key: str, vectorstore):
    llm = ChatGroq(model=LLM_MODEL, temperature=0.2, api_key=api_key)
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    condense_chain = CONDENSE_PROMPT | llm | StrOutputParser()

    def retrieve(inputs):
        if inputs["chat_history"]:
            standalone_q = condense_chain.invoke(inputs)
        else:
            standalone_q = inputs["input"]
        docs = retriever.invoke(standalone_q)
        return docs

    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    def full_chain(inputs):
        docs = retrieve(inputs)
        context = format_docs_for_context(docs)
        answer = answer_chain.invoke({**inputs, "context": context})
        return {"answer": answer, "source_documents": docs}

    return full_chain


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.title("🛠️ GigaCorp Customer Support")
st.caption("Ask me about shipping, returns, business hours, or membership tiers.")

with st.sidebar:
    st.header("Settings")
    default_key = get_api_key()
    api_key_input = st.text_input(
        "Groq API Key",
        value=default_key,
        type="password",
        help="Get a free key at https://console.groq.com/keys. "
             "For a deployed app, set this in Streamlit secrets instead.",
    )
    st.divider()
    st.markdown("**Knowledge base:** `gigacorp_faq.txt`")
    st.markdown("Covers: shipping, returns, business hours, service tiers, order issues.")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if not api_key_input:
    st.info("👋 Enter your Groq API key in the sidebar to start chatting.")
    st.stop()

vectorstore = build_vectorstore(_cache_key="v1")
chain = build_chain(api_key_input, vectorstore)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for i, d in enumerate(msg["sources"], start=1):
                    st.markdown(
                        f"**[{i}] {d.metadata['section']}** "
                        f"(`{d.metadata['source']}`, line {d.metadata['line']})"
                    )
                    st.caption(d.page_content)

user_input = st.chat_input("e.g. Do you ship to India?")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input, "sources": None})
    with st.chat_message("user"):
        st.markdown(user_input)

    chat_history = []
    for m in st.session_state.messages[:-1]:
        if m["role"] == "user":
            chat_history.append(HumanMessage(content=m["content"]))
        else:
            chat_history.append(AIMessage(content=m["content"]))

    with st.chat_message("assistant"):
        with st.spinner("Looking that up..."):
            try:
                result = chain({"input": user_input, "chat_history": chat_history})
                answer = result["answer"]
                sources = result["source_documents"]
            except Exception as e:
                answer = f"Sorry, something went wrong: {e}"
                sources = []

        st.markdown(answer)
        if sources:
            with st.expander("📚 Sources"):
                for i, d in enumerate(sources, start=1):
                    st.markdown(
                        f"**[{i}] {d.metadata['section']}** "
                        f"(`{d.metadata['source']}`, line {d.metadata['line']})"
                    )
                    st.caption(d.page_content)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
