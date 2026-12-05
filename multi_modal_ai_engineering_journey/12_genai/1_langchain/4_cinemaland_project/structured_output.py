import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

prompt_path = Path("./prompts/movie_extraction_SO.txt")
prompt_template = prompt_path.read_text(encoding="utf-8")

model = ChatGroq(
    model="openai/gpt-oss-20b"
)

class Movie(BaseModel):
    movie_title: str
    release_year: Optional[int] = None
    genres: List[str]
    director: List[str]
    cast: List[str]
    rating: Optional[float] = None
    plot_summary: str

parser = PydanticOutputParser(pydantic_object=Movie)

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
            ("system", f"{prompt_template} " + "{format_instructions}"),
            ("human", "Extract information from this paragraph:\n{paragraph}")
        ])

        final_prompt = prompt.invoke({
            "paragraph": paragraph,
            "format_instructions": parser.get_format_instructions()
        })

        response = model.invoke(final_prompt)
        movie_data = parser.parse(response.content)

        st.subheader("Extracted Movie Information")
        st.write(movie_data)
