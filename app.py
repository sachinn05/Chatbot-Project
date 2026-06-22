"""
Optional bonus: a simple web chat interface for demoing the bot.
Run with:  streamlit run app.py
(requires: pip install streamlit)
"""

import streamlit as st
from chatbot import SupportChatbot

st.set_page_config(page_title="AI Customer Support", page_icon="💬")
st.title("💬 Intelligent Customer Support Chatbot")

if "bot" not in st.session_state:
    with st.spinner("Loading models (first run can take a minute)..."):
        st.session_state.bot = SupportChatbot()
    st.session_state.messages = []

for role, text in st.session_state.messages:
    with st.chat_message(role):
        st.write(text)

user_input = st.chat_input("Type your message...")
if user_input:
    st.session_state.messages.append(("user", user_input))
    with st.chat_message("user"):
        st.write(user_input)

    response, tag, score = st.session_state.bot.get_response(user_input)
    st.session_state.messages.append(("assistant", response))
    with st.chat_message("assistant"):
        st.write(response)
