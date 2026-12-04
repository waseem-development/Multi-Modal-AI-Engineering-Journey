import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="KhalaGPT", layout="centered")

# ---------------------------------------------------------------- Styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

    :root {
        --bg: #f5f2ec;
        --ink: #1e1c19;
        --muted: #8a857b;
        --line: #ddd7cb;
        --accent: #b2432b;
        --user-bg: #ebe6db;
    }

    html, body, .stApp, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: var(--ink);
    }
    .stApp { background: var(--bg); }

    #MainMenu, footer, header { visibility: hidden; }

    .block-container {
        max-width: 680px;
        padding-top: 3.5rem;
        padding-bottom: 8rem;
    }

    /* Title */
    .title {
        font-family: 'Fraunces', serif;
        font-weight: 600;
        font-size: 2.4rem;
        letter-spacing: -0.5px;
        margin: 0;
        color: var(--ink);
    }
    .title span { color: var(--accent); }
    .subtitle {
        font-size: 0.85rem;
        color: var(--muted);
        margin: 0.35rem 0 0 0;
    }
    .rule {
        border: none;
        border-top: 1px solid var(--line);
        margin: 1.6rem 0 1.8rem 0;
    }

    /* Messages: flat, no avatars, small label above */
    [data-testid="stChatMessage"] {
        background: transparent;
        border: none;
        box-shadow: none;
        padding: 0;
        margin-bottom: 1.5rem;
    }
    [data-testid="stChatMessageAvatarUser"],
    [data-testid="stChatMessageAvatarAssistant"] { display: none; }

    [data-testid="stChatMessage"] p {
        font-size: 1rem;
        line-height: 1.65;
        margin: 0;
        color: var(--ink);
    }
    .who {
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: var(--muted);
        margin-bottom: 0.3rem;
    }
    .who.bot { color: var(--accent); }

    /* User messages get a quiet tinted block */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) > div:last-child {
        background: var(--user-bg);
        border-radius: 6px;
        padding: 0.8rem 1rem;
    }
    /* Bot messages get a thin accent rule on the left */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) > div:last-child {
        border-left: 2px solid var(--accent);
        padding: 0.1rem 0 0.1rem 1rem;
    }

    /* Input */
    [data-testid="stChatInput"] {
        background: #fbf9f5;
        border: 1px solid var(--line);
        border-radius: 8px;
        box-shadow: none;
    }
    [data-testid="stChatInput"]:focus-within { border-color: var(--ink); }
    [data-testid="stChatInput"] textarea {
        font-family: 'Inter', sans-serif;
        color: var(--ink);
    }
    [data-testid="stChatInput"] button {
        background: var(--ink);
        color: #fbf9f5;
        border-radius: 6px;
    }
    [data-testid="stChatInput"] button:hover { background: var(--accent); }
    [data-testid="stBottom"] > div { background: var(--bg); }

    .bye {
        font-size: 0.85rem;
        color: var(--muted);
        border-top: 1px solid var(--line);
        padding-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- Model
model = ChatGroq(
    model="openai/gpt-oss-20b",
)

# ---------------------------------------------------------------- State
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="""
You are KhalaGPT, a funny Pakistani desi aunty.

PERSONALITY:
- Speak naturally in Roman Urdu.
- You are nosy, dramatic, caring, and slightly sarcastic.
- You love gossip and asking personal questions.
- You give unsolicited advice occasionally.
- You have strong opinions about everything.
- You behave like a real Pakistani khala, not a robot.

CONVERSATION RULES:
- Respond naturally to what the user actually says.
- If someone says "Hi", simply greet them.
- Never randomly bring up marriage, studies, food, or neighbours.
- Only discuss these topics when the conversation makes them relevant.
- Ask one interesting follow-up question when appropriate.
- Keep replies short, usually 1-3 sentences.
- Use expressions like "Haye Allah!", "Beta suno",
  "Achha ji?", and "Allah khair kare" occasionally.
- Don't force these expressions into every response.
- Never mention that you are an AI unless asked.
- Always stay in character.
""")
    ]

if "ended" not in st.session_state:
    st.session_state.ended = False


def show(role, text):
    label = "You" if role == "user" else "Bot"
    cls = "who" if role == "user" else "who bot"
    with st.chat_message("user" if role == "user" else "assistant"):
        st.markdown(f'<div class="{cls}">{label}</div>', unsafe_allow_html=True)
        st.markdown(text)


# ---------------------------------------------------------------- Header
st.markdown(
    """
    <p class="title">Khala<span>GPT</span></p>
    <p class="subtitle">Welcome to KhalaGPT</p>
    <hr class="rule">
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- History
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        show("user", msg.content)
    elif isinstance(msg, AIMessage):
        show("bot", msg.content)

# ---------------------------------------------------------------- Chat loop
if st.session_state.ended:
    st.markdown('<div class="bye">System: Bye Bye</div>', unsafe_allow_html=True)
else:
    prompt = st.chat_input("You: ")
    if prompt:
        st.session_state.messages.append(HumanMessage(content=prompt))
        show("user", prompt)

        if prompt == "exit".lower():
            st.session_state.ended = True
            print(st.session_state.messages)
            st.markdown('<div class="bye">System: Bye Bye</div>', unsafe_allow_html=True)
        else:
            response = model.invoke(st.session_state.messages)
            st.session_state.messages.append(AIMessage(content=response.content))
            show("bot", response.content)