import streamlit as st
import time
from retriver import load_resources, Reciprocal_Rank_Fusion, flashrank_search
from chat_completion import get_chat_completion, get_gemini_chat_completion

def show_timed_msg():               #show a message for 4 seconds when the conversation is cleared
    placeholder = st.empty()
    placeholder.success("Conversation Cleared")
    time.sleep(4)
    placeholder.empty()

@st.cache_resource
def get_backend():
    return load_resources()


st.title("Apple Financial Statements RAG")
st.caption("Ask about Apple financial statements for FY26_Q3.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
    if message.get("time") is not None:
        retrival_time, generation_time = message["time"]
        st.caption(f"Retrival time: {retrival_time:.4f} seconds | Generation time: {generation_time:.4f} seconds")
    if message.get("sources"):
        with st.expander("Your retrival sources & scores"):
            for score, chunk_id, chunk in message["sources"]:
                st.write(f"Score: {score:.4f}, Chunk ID: {chunk_id}")
                st.write(chunk[:500] + "...")

prompt = st.chat_input("Enter your message here")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    backend = get_backend()
    r_start = time.perf_counter()
    results = flashrank_search(prompt, backend, 20) if prompt else []
    retrival_time = time.perf_counter() - r_start

    text_sources = []
    try:
        g_start = time.perf_counter()
        bot_response = get_gemini_chat_completion(results, prompt)
        if not bot_response:
            bot_response = get_chat_completion(results, prompt)
        generation_time = time.perf_counter() - g_start
        if bot_response:
            with st.chat_message("assistant"):
                st.markdown(bot_response)
            st.caption(f"Retrival time: {retrival_time:.4f} seconds | Generation time: {generation_time:.4f} seconds")
            with st.expander("Your retrival sources & scores"):
                for score, chunk_id, chunk in results:
                    text_sources.append((score, chunk_id, chunk))
                    st.write(f"Score: {score:.4f}, Chunk ID: {chunk_id}")
                    st.write(chunk[:500] + "...")
            st.session_state.messages.append({
                "role": "assistant",
                "content": bot_response,
                "sources": text_sources,
                "time": (retrival_time, generation_time)
            })
    except Exception as e:
        st.error(str(e))

with st.sidebar:
    st.button("Clear Conversation", on_click=lambda: st.session_state.messages.clear())


    #might add a st.slider for top_k results
