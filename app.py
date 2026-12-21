import streamlit as st
import time

def show_timed_msg():               #show a message for 4 seconds when the conversation is cleared
    placeholder = st.empty()
    placeholder.success("Conversation Cleared")
    time.sleep(4)
    placeholder.empty()

st.title("Apple Financial Statements RAG")
st.caption("Ask about Apple financial statements for FY26_Q3.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Enter your message here")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

bot_response = "I don't have enough information in the document to answer that."
if bot_response:
    with st.chat_message("assistant"):
        st.markdown(bot_response)
    st.session_state.messages.append({
        "role": "assistant",
        "content": bot_response
    })

with st.sidebar:
    st.button("Clear Conversation", on_click=lambda: st.session_state.messages.clear())
    show_timed_msg()

    #maybe add a st.slider for top_k results