import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path

load_dotenv()

# Load prompt from file
prompt_path = Path("./prompts/movie_extraction.txt")
prompt_template = prompt_path.read_text(encoding="utf-8")

# Initialize model
model = ChatGroq(
    model="openai/gpt-oss-20b"
)

# Streamlit UI
st.title("🎬 CinemaLand")
st.write("Extract useful information from movie descriptions.")

paragraph = st.text_area(
    "Enter a paragraph about a movie:",
    height=200,
    placeholder="Enter your movie description here..."
)

if st.button("Extract Information"):

    if not paragraph.strip():
        st.warning("Please enter a movie description.")

    else:
        prompt = ChatPromptTemplate.from_messages([
            ("system", prompt_template),
            ("human", "Extract information from this paragraph:\n{paragraph}")
        ])

        final_prompt = prompt.invoke({
            "paragraph": paragraph
        })

        response = model.invoke(final_prompt)

        st.subheader("Extracted Movie Information")
        st.write(response.content)
