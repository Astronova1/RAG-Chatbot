import streamlit as st

st.title("Apple Financial Statements RAG")
st.caption("Ask about Apple financial statements for FY26_Q3.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
