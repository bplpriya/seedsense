"""
SeedSense — RAG-Powered Agricultural Assistant
Streamlit Chat Interface
"""

import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="SeedSense — Agricultural Assistant",
    page_icon="🌾",
    layout="wide"
)

st.markdown("""
<style>
    .main-header {font-size: 2rem; font-weight: bold; color: #2d6a4f;}
    .sub-header {color: #555; font-size: 1rem; margin-bottom: 1rem;}
    .source-badge {background: #e8f5e9; padding: 4px 10px; border-radius: 12px;
                   font-size: 0.8rem; color: #2d6a4f; margin-right: 5px;}
    .user-msg {background: #e3f2fd; padding: 10px 15px; border-radius: 10px; margin: 5px 0; color: #1a1a1a !important;}
    .bot-msg {background: #f1f8e9; padding: 10px 15px; border-radius: 10px; margin: 5px 0; color: #1a1a1a !important;}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-header">🌾 SeedSense</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">RAG-powered agricultural assistant for NO.5 Seeds and Bejo Seeds distributors in Andhra Pradesh</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/wheat.png", width=80)
    st.title("About SeedSense")
    st.markdown("""
    SeedSense uses **Retrieval-Augmented Generation (RAG)** to answer questions about:
    - 🌶️ Seed varieties & planting guides
    - 📅 Seasonal crop calendars
    - 💰 Pricing & bulk discounts
    - 🗺️ District-wise crop preferences
    - 🌱 Crop management tips
    - 📦 Storage & handling guidelines
    """)

    st.divider()
    st.markdown("**Tech Stack**")
    st.markdown("""
    - **Embeddings**: all-MiniLM-L6-v2
    - **Vector Store**: FAISS
    - **LLM**: Mistral-7B-Instruct
    - **Framework**: LangChain
    - **API**: FastAPI
    """)

    st.divider()
    top_k = st.slider("Documents to retrieve", 1, 5, 3)

    if st.button("🔄 Check API Status"):
        try:
            r = requests.get(f"{API_URL}/health", timeout=5)
            if r.json().get("rag_loaded"):
                st.success("API Connected ✅")
            else:
                st.warning("API loading...")
        except:
            st.error("API not reachable ❌")

# Sample questions
st.markdown("### 💬 Ask me anything about seeds and farming")

sample_questions = [
    "When should I plant cabbage in Andhra Pradesh?",
    "What is the price of Bejo Cauliflower seeds?",
    "Which crops are best for Kharif season in Guntur?",
    "How much chilli seed do I need per acre?",
    "What are the storage guidelines for onion seeds?",
    "Which district has highest demand for tomato seeds?",
]

cols = st.columns(3)
selected_sample = None
for i, q in enumerate(sample_questions):
    if cols[i % 3].button(q, key=f"sample_{i}", use_container_width=True):
        selected_sample = q

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-msg">👤 <b>You:</b> {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-msg">🌾 <b>SeedSense:</b> {msg["content"]}</div>', unsafe_allow_html=True)
        if msg.get("sources"):
            cols_src = st.columns(len(msg["sources"]))
            for i, src in enumerate(msg["sources"]):
                cols_src[i].markdown(
                    f'<span class="source-badge">📄 {src["title"]} ({src["relevance_score"]:.2f})</span>',
                    unsafe_allow_html=True
                )

# Input
st.divider()
user_input = st.chat_input("Ask about seeds, planting seasons, pricing, crop management...")

# Use sample question if clicked
query = selected_sample or user_input

if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})

    # Query API
    with st.spinner("🔍 Searching knowledge base and generating answer..."):
        try:
            response = requests.post(
                f"{API_URL}/query",
                json={"question": query, "top_k": top_k},
                timeout=60
            )
            result = response.json()
            answer = result["answer"]
            sources = result["sources"]
            chunks = result["retrieved_chunks"]

            # Add bot message
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

            st.rerun()

        except requests.exceptions.Timeout:
            st.error("Request timed out — LLM is taking too long. Try again!")
        except Exception as e:
            st.error(f"Error: {e}. Make sure the API is running at {API_URL}")

# Clear chat
if st.session_state.messages:
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()
