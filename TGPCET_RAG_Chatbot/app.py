
import os
from pathlib import Path

import streamlit as st
import chromadb
from openai import OpenAI

# Page settings
st.set_page_config(
    page_title="TGPCET AI Chatbot",
    page_icon="🎓",
    layout="centered"
)

# Read settings
def setting(name, default=None):
    try:
        value = st.secrets.get(name, None)
    except Exception:
        value = None
    return value or os.getenv(name, default)


API_KEY = setting("OPENAI_API_KEY")
CHAT_MODEL = setting("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = setting("EMBED_MODEL", "text-embedding-3-small")

DB_DIR = setting(
    "DB_DIR",
    str(Path(__file__).parent / "vector_database")
)

COLLECTION = setting("COLLECTION_NAME", "tgpcet_knowledge")
TOP_K = int(setting("TOP_K", "5"))

# Departments
DEPARTMENTS = [
    "All departments", "AIML", "CSE", "Data Science",
    "Cyber Security", "IT", "ECE", "ECS", "Mechanical",
    "Civil", "Electrical", "Aeronautical", "Biotechnology",
    "Basic Science", "Diploma", "MBA", "MCA", "BBA", "BCA",
    "College Information"
]

# Chatbot interface
st.title("🎓 TGPCET AI Chatbot")

st.caption(
    "Your college information assistant — ask about departments, "
    "courses, syllabus, calendars and student services."
)

# API key check
if not API_KEY:
    st.error(
        "Please add OPENAI_API_KEY in Streamlit Settings → Secrets."
    )
    st.stop()

client = OpenAI(api_key=API_KEY)

# Database connection
@st.cache_resource
def get_collection():
    db = chromadb.PersistentClient(path=DB_DIR)

    return db.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )


collection = get_collection()
doc_count = collection.count()

# Sidebar
with st.sidebar:
    st.header("Search settings")

    department = st.selectbox(
        "Department / course",
        DEPARTMENTS
    )

    top_k = st.slider(
        "Document sections",
        1,
        10,
        TOP_K
    )

    st.divider()

    st.caption(
        "Answers are based on the official documents indexed by the administrator."
    )

# Knowledge base status
st.caption(f"Knowledge base: {doc_count} indexed sections")

if doc_count == 0:
    st.warning(
        "The knowledge base is empty. Add official TGPCET documents, "
        "run ingest.py, and deploy the updated vector_database folder."
    )

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User question
question = st.chat_input("Ask a question about TGPCET...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            if doc_count == 0:

                answer = (
                    "The TGPCET knowledge base has not been populated yet. "
                    "Please ask the administrator to add and index official college documents."
                )

                sources = []

            else:

                # Create question embedding
                embedding = client.embeddings.create(
                    model=EMBED_MODEL,
                    input=question
                ).data[0].embedding

                # Department filter
                where = (
                    {"department": department}
                    if department != "All departments"
                    else None
                )

                # Search database
                result = collection.query(
                    query_embeddings=[embedding],
                    n_results=min(top_k, doc_count),
                    where=where,
                    include=[
                        "documents",
                        "metadatas",
                        "distances"
                    ]
                )

                docs = result.get("documents", [[]])[0]
                metas = result.get("metadatas", [[]])[0]

                if not docs:

                    answer = (
                        "I could not find this information in the indexed "
                        "TGPCET documents. Try selecting All departments "
                        "or contact the college office."
                    )

                    sources = []

                else:

                    context = []
                    sources = []

                    for i, (doc, meta) in enumerate(
                        zip(docs, metas), 1
                    ):

                        source = meta.get(
                            "source", "Unknown file"
                        )

                        page = meta.get("page", "N/A")

                        dept = meta.get(
                            "department", "Unclassified"
                        )

                        context.append(
                            f"[Source {i}: {source}, "
                            f"page/section {page}, "
                            f"department {dept}]\n{doc}"
                        )

                        sources.append((source, page, dept))

                    # Corrected context formatting
                    context_text = "\n\n".join(context)

                    # System instructions
                    SYSTEM_PROMPT = (
                        "You are the TGPCET College AI Assistant. "
                        "Answer in simple, clear language using ONLY "
                        "the supplied college document context. "
                        "If the answer is absent, say: "
                        "'I could not find this information in the "
                        "indexed TGPCET documents.' "
                        "Never guess fees, dates, faculty names, policies "
                        "or contact details. If sources conflict, "
                        "explain the conflict and mention the source/year."
                    )

                    # Chat messages
                    messages = [
                        {
                            "role": "system",
                            "content": SYSTEM_PROMPT
                        },
                        {
                            "role": "user",
                            "content": (
                                "DOCUMENT CONTEXT:\n"
                                + context_text
                                + "\n\nSTUDENT QUESTION:\n"
                                + question
                            )
                        }
                    ]

                    # Generate answer
                    response = client.chat.completions.create(
                        model=CHAT_MODEL,
                        temperature=0.2,
                        messages=messages
                    )

                    answer = (
                        response.choices[0].message.content
                        or "I could not generate an answer from the indexed documents."
                    )

            # Display answer
            st.markdown(answer)

            # Display sources
            if sources:

                with st.expander("Sources used"):

                    for source, page, dept in sources:

                        st.write(
                            f"- **{source}** — "
                            f"page/section: {page} — "
                            f"department: {dept}"
                        )

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as exc:

            st.error(f"Chatbot error: {exc}")

# Clear chat
if st.button("Clear chat history"):

    st.session_state.messages = []

    st.rerun()

import os
from pathlib import Path

import streamlit as st
import chromadb
from openai import OpenAI

# Page settings
st.set_page_config(
    page_title="TGPCET AI Chatbot",
    page_icon="🎓",
    layout="centered"
)

# Read settings
def setting(name, default=None):
    try:
        value = st.secrets.get(name, None)
    except Exception:
        value = None
    return value or os.getenv(name, default)


API_KEY = setting("OPENAI_API_KEY")
CHAT_MODEL = setting("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = setting("EMBED_MODEL", "text-embedding-3-small")

DB_DIR = setting(
    "DB_DIR",
    str(Path(__file__).parent / "vector_database")
)

COLLECTION = setting("COLLECTION_NAME", "tgpcet_knowledge")
TOP_K = int(setting("TOP_K", "5"))

# Departments
DEPARTMENTS = [
    "All departments", "AIML", "CSE", "Data Science",
    "Cyber Security", "IT", "ECE", "ECS", "Mechanical",
    "Civil", "Electrical", "Aeronautical", "Biotechnology",
    "Basic Science", "Diploma", "MBA", "MCA", "BBA", "BCA",
    "College Information"
]

# Chatbot interface
st.title("🎓 TGPCET AI Chatbot")

st.caption(
    "Your college information assistant — ask about departments, "
    "courses, syllabus, calendars and student services."
)

# API key check
if not API_KEY:
    st.error(
        "Please add OPENAI_API_KEY in Streamlit Settings → Secrets."
    )
    st.stop()

client = OpenAI(api_key=API_KEY)

# Database connection
@st.cache_resource
def get_collection():
    db = chromadb.PersistentClient(path=DB_DIR)

    return db.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"}
    )


collection = get_collection()
doc_count = collection.count()

# Sidebar
with st.sidebar:
    st.header("Search settings")

    department = st.selectbox(
        "Department / course",
        DEPARTMENTS
    )

    top_k = st.slider(
        "Document sections",
        1,
        10,
        TOP_K
    )

    st.divider()

    st.caption(
        "Answers are based on the official documents indexed by the administrator."
    )

# Knowledge base status
st.caption(f"Knowledge base: {doc_count} indexed sections")

if doc_count == 0:
    st.warning(
        "The knowledge base is empty. Add official TGPCET documents, "
        "run ingest.py, and deploy the updated vector_database folder."
    )

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User question
question = st.chat_input("Ask a question about TGPCET...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            if doc_count == 0:

                answer = (
                    "The TGPCET knowledge base has not been populated yet. "
                    "Please ask the administrator to add and index official college documents."
                )

                sources = []

            else:

                # Create question embedding
                embedding = client.embeddings.create(
                    model=EMBED_MODEL,
                    input=question
                ).data[0].embedding

                # Department filter
                where = (
                    {"department": department}
                    if department != "All departments"
                    else None
                )

                # Search database
                result = collection.query(
                    query_embeddings=[embedding],
                    n_results=min(top_k, doc_count),
                    where=where,
                    include=[
                        "documents",
                        "metadatas",
                        "distances"
                    ]
                )

                docs = result.get("documents", [[]])[0]
                metas = result.get("metadatas", [[]])[0]

                if not docs:

                    answer = (
                        "I could not find this information in the indexed "
                        "TGPCET documents. Try selecting All departments "
                        "or contact the college office."
                    )

                    sources = []

                else:

                    context = []
                    sources = []

                    for i, (doc, meta) in enumerate(
                        zip(docs, metas), 1
                    ):

                        source = meta.get(
                            "source", "Unknown file"
                        )

                        page = meta.get("page", "N/A")

                        dept = meta.get(
                            "department", "Unclassified"
                        )

                        context.append(
                            f"[Source {i}: {source}, "
                            f"page/section {page}, "
                            f"department {dept}]\n{doc}"
                        )

                        sources.append((source, page, dept))

                    # Corrected context formatting
                    context_text = "\n\n".join(context)

                    # System instructions
                    SYSTEM_PROMPT = (
                        "You are the TGPCET College AI Assistant. "
                        "Answer in simple, clear language using ONLY "
                        "the supplied college document context. "
                        "If the answer is absent, say: "
                        "'I could not find this information in the "
                        "indexed TGPCET documents.' "
                        "Never guess fees, dates, faculty names, policies "
                        "or contact details. If sources conflict, "
                        "explain the conflict and mention the source/year."
                    )

                    # Chat messages
                    messages = [
                        {
                            "role": "system",
                            "content": SYSTEM_PROMPT
                        },
                        {
                            "role": "user",
                            "content": (
                                "DOCUMENT CONTEXT:\n"
                                + context_text
                                + "\n\nSTUDENT QUESTION:\n"
                                + question
                            )
                        }
                    ]

                    # Generate answer
                    response = client.chat.completions.create(
                        model=CHAT_MODEL,
                        temperature=0.2,
                        messages=messages
                    )

                    answer = (
                        response.choices[0].message.content
                        or "I could not generate an answer from the indexed documents."
                    )

            # Display answer
            st.markdown(answer)

            # Display sources
            if sources:

                with st.expander("Sources used"):

                    for source, page, dept in sources:

                        st.write(
                            f"- **{source}** — "
                            f"page/section: {page} — "
                            f"department: {dept}"
                        )

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as exc:

            st.error(f"Chatbot error: {exc}")

# Clear chat
if st.button("Clear chat history"):

    st.session_state.messages = []

    st.rerun()
