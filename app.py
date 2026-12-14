
import os
import re
import hashlib

import streamlit as st
import fitz
import faiss
import numpy as np

from groq import Groq
from sentence_transformers import SentenceTransformer


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --primary: #7657F6;
    --secondary: #20C5C8;
    --dark: #172033;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 8% 2%, rgba(118,87,246,.13), transparent 28%),
        radial-gradient(circle at 92% 12%, rgba(32,197,200,.12), transparent 25%),
        #f7f8fc;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--dark);
}

.hero {
    padding: 30px;
    border-radius: 22px;
    color: white;
    background: linear-gradient(
        115deg,
        #4934B8,
        #7657F6,
        #16BFC2
    );
    box-shadow: 0 16px 40px rgba(79,66,180,.20);
    animation: fadeIn .7s ease-out;
    margin-bottom: 25px;
}

.hero h1 {
    color: white !important;
    font-size: clamp(30px, 4vw, 42px);
}

.hero p {
    color: rgba(255,255,255,.9);
    font-size: 16px;
}

.glass-card {
    background: rgba(255,255,255,.9);
    border: 1px solid rgba(118,87,246,.12);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 8px 28px rgba(29,40,74,.055);
}

.stButton button {
    border-radius: 12px;
    font-weight: 700;
    transition: .2s ease;
}

.stButton button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(118,87,246,.2);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #f0edff,
        #f8fbff
    );
}

[data-testid="stChatMessage"] {
    background: rgba(255,255,255,.9);
    border: 1px solid #eeeff6;
    border-radius: 16px;
    padding: 12px;
}

@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@media(max-width: 700px) {
    .hero {
        padding: 20px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. CONFIGURATION
# =========================================================

DEFAULT_MODEL = "llama-3.3-70b-versatile"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# =========================================================
# 4. SESSION STATE
# =========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "doc_signature" not in st.session_state:
    st.session_state.doc_signature = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "embedding_model" not in st.session_state:
    st.session_state.embedding_model = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# =========================================================
# 5. LOAD EMBEDDING MODEL
# =========================================================

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():

    model = SentenceTransformer(EMBEDDING_MODEL)

    return model


# =========================================================
# 6. PDF TEXT EXTRACTION
# =========================================================

def extract_pdf(uploaded_file):

    pdf = fitz.open(
        stream=uploaded_file.getvalue(),
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text("text")

        text = text.strip()

        if text:

            pages.append({
                "page": page_number,
                "text": text
            })

    pdf.close()

    return pages


# =========================================================
# 7. TEXT CHUNKING
# =========================================================

def create_chunks(pages, tokenizer, chunk_size, overlap):

    chunks = []

    step = max(1, chunk_size - overlap)

    for page in pages:

        text = re.sub(
            r"\s+",
            " ",
            page["text"]
        ).strip()

        if not text:
            continue

        token_ids = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        for start in range(0, len(token_ids), step):

            chunk_tokens = token_ids[
                start:start + chunk_size
            ]

            if not chunk_tokens:
                continue

            chunk_text = tokenizer.decode(
                chunk_tokens,
                skip_special_tokens=True
            ).strip()

            if len(chunk_text) > 30:

                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            if start + chunk_size >= len(token_ids):
                break

    return chunks


# =========================================================
# 8. GENERATE EMBEDDINGS
# =========================================================

def generate_embeddings(chunks, model):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32
    )

    return embeddings.astype("float32")


# =========================================================
# 9. BUILD FAISS VECTOR DATABASE
# =========================================================

def build_vector_database(chunks, model):

    embeddings = generate_embeddings(
        chunks,
        model
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# =========================================================
# 10. RETRIEVE RELEVANT CHUNKS
# =========================================================

def retrieve_relevant_chunks(
    question,
    model,
    index,
    chunks,
    top_k
):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(
        query_embedding,
        min(top_k, len(chunks))
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx >= 0:

            result = chunks[int(idx)].copy()

            result["score"] = float(score)

            results.append(result)

    return results


# =========================================================
# 11. GROQ API RESPONSE
# =========================================================

def generate_answer(
    question,
    context_chunks,
    api_key,
    model_name
):

    if not api_key:

        raise ValueError(
            "Please enter your Groq API key in the sidebar."
        )

    if not model_name:

        raise ValueError(
            "Please enter a Groq model name."
        )

    context = "\n\n".join(
        [
            f"[Page {item['page']}]\n{item['text']}"
            for item in context_chunks
        ]
    )

    system_prompt = """
    You are DocuMind AI, an intelligent PDF assistant.

    Your task is to answer questions using the
    information retrieved from the uploaded document.

    Rules:

    1. Use the provided document context as your
       primary source.

    2. Do not invent information.

    3. If the answer is not available in the document,
       clearly say that you could not find it.

    4. Keep answers clear, structured and helpful.

    5. Include page references in your answers
       using this format: [Page 3].

    6. You may explain technical concepts in simple
       language when necessary.
    """

    user_prompt = f"""
    DOCUMENT CONTEXT:

    {context}

    USER QUESTION:

    {question}

    Answer using the retrieved document context.
    Include relevant page references.
    """

    client = Groq(
        api_key=api_key
    )

    response = client.chat.completions.create(

        model=model_name,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0.2,

        max_tokens=1200
    )

    return response.choices[0].message.content


# =========================================================
# 12. SIDEBAR CONFIGURATION
# =========================================================

with st.sidebar:

    st.markdown("## 🧠 DocuMind AI")

    st.caption(
        "Your intelligent PDF research assistant"
    )

    st.divider()

    st.markdown("### Model Configuration")

    try:

        default_api_key = st.secrets.get(
            "GROQ_API_KEY",
            ""
        )

    except Exception:

        default_api_key = os.getenv(
            "GROQ_API_KEY",
            ""
        )

    api_key = st.text_input(

        "Groq API Key",

        value=default_api_key,

        type="password",

        placeholder="Enter your Groq API key",

        help="Your manually entered key overrides the default key."
    )

    model_name = st.text_input(

        "Model Name",

        value=DEFAULT_MODEL,

        help="Enter a model ID supported by your Groq account."
    ).strip()

    st.caption(
        "Get API key: console.groq.com/keys"
    )

    st.divider()

    st.markdown("### Retrieval Settings")

    chunk_size = st.slider(
        "Chunk Size (tokens)",
        min_value=250,
        max_value=900,
        value=500,
        step=50
    )

    chunk_overlap = st.slider(
        "Chunk Overlap",
        min_value=0,
        max_value=180,
        value=80,
        step=10
    )

    top_k = st.slider(
        "Retrieved Chunks",
        min_value=2,
        max_value=8,
        value=4
    )

    st.divider()

    if st.button(
        "Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

    if st.button(
        "Remove Document",
        use_container_width=True
    ):

        st.session_state.doc_signature = None

        st.session_state.chunks = []

        st.session_state.index = None

        st.session_state.document_name = None

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.caption(
        "Embeddings run locally. Groq generates AI responses."
    )


# =========================================================
# 13. MAIN HEADER
# =========================================================

st.markdown("""
<div class="hero">

    <p style="letter-spacing:2px;font-weight:700;">
        READ • RETRIEVE • UNDERSTAND
    </p>

    <h1>Chat with your documents.</h1>

    <p>
        Upload your PDF, ask questions, and get
        intelligent answers powered by RAG.
    </p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 14. PDF UPLOAD SECTION
# =========================================================

left, right = st.columns(
    [1.35, 1],
    gap="large"
)

with left:

    st.markdown("### 1. Upload your PDF")

    uploaded_file = st.file_uploader(

        "Choose a PDF document",

        type=["pdf"],

        label_visibility="collapsed"
    )

with right:

    st.markdown("### How it works")

    st.markdown("""
    <div class="glass-card">

    <b>PDF → Text → Chunks → Embeddings</b>

    <br><br>

    <b>Embeddings → FAISS → Retrieval</b>

    <br><br>

    <b>Groq LLM → AI Answer</b>

    <p style="color:#667085;font-size:13px;">
    Your document is processed during your
    application session.
    </p>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 15. PROCESS UPLOADED PDF
# =========================================================

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    signature = hashlib.sha256(
        file_bytes
    ).hexdigest()

    if signature != st.session_state.doc_signature:

        with st.spinner(
            "Processing PDF and creating vector database..."
        ):

            try:

                pages = extract_pdf(
                    uploaded_file
                )

                if not pages:

                    st.error(
                        "No selectable text found. "
                        "This may be a scanned PDF. "
                        "Please upload a searchable PDF."
                    )

                    st.stop()

                embedding_model = load_embedding_model()

                tokenizer = embedding_model.tokenizer

                chunks = create_chunks(

                    pages,

                    tokenizer,

                    chunk_size,

                    chunk_overlap
                )

                if not chunks:

                    st.error(
                        "Unable to create document chunks."
                    )

                    st.stop()

                vector_index = build_vector_database(

                    chunks,

                    embedding_model
                )

                st.session_state.doc_signature = signature

                st.session_state.chunks = chunks

                st.session_state.index = vector_index

                st.session_state.embedding_model = embedding_model

                st.session_state.document_name = uploaded_file.name

                st.session_state.messages = []

                st.success(
                    f"Successfully indexed {len(pages)} pages "
                    f"into {len(chunks)} chunks!"
                )

            except Exception as e:

                st.error(
                    f"PDF processing failed: {str(e)}"
                )

                st.stop()


# =========================================================
# 16. DOCUMENT INFORMATION
# =========================================================

if st.session_state.index is not None:

    st.divider()

    st.markdown("### 2. Ask Questions")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Document",
        st.session_state.document_name
    )

    col2.metric(
        "Total Chunks",
        len(st.session_state.chunks)
    )

    col3.metric(
        "Vector Database",
        "FAISS"
    )


# =========================================================
# 17. DISPLAY CHAT HISTORY
# =========================================================

if st.session_state.index is not None:

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

            if message.get("sources"):

                with st.expander(
                    "View Retrieved Sources"
                ):

                    for source in message["sources"]:

                        st.markdown(
                            f"**Page {source['page']}** "
                            f"| Similarity: {source['score']:.3f}"
                        )

                        st.write(
                            source["text"]
                        )


# =========================================================
# 18. USER QUESTION AND AI RESPONSE
# =========================================================

if st.session_state.index is not None:

    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        st.session_state.messages.append({

            "role": "user",

            "content": question

        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Searching document and generating answer..."
                ):

                    embedding_model = (
                        st.session_state.embedding_model
                        or load_embedding_model()
                    )

                    relevant_chunks = retrieve_relevant_chunks(

                        question,

                        embedding_model,

                        st.session_state.index,

                        st.session_state.chunks,

                        top_k
                    )

                    answer = generate_answer(

                        question,

                        relevant_chunks,

                        api_key,

                        model_name
                    )

                st.markdown(answer)

                with st.expander(
                    "View Retrieved Sources"
                ):

                    for source in relevant_chunks:

                        st.markdown(
                            f"**Page {source['page']}** "
                            f"| Similarity: {source['score']:.3f}"
                        )

                        st.write(
                            source["text"]
                        )

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": relevant_chunks

                })

            except Exception as e:

                error_message = (
                    f"Unable to generate response: {str(e)}"
                )

                st.error(error_message)

                st.session_state.messages.append({

                    "role": "assistant",

                    "content": error_message

                })


# =========================================================
# 19. EMPTY STATE
# =========================================================

if st.session_state.index is None:

    st.markdown("""
    <div class="glass-card">

        <h3>Your workspace is ready!</h3>

        <p style="color:#667085;">
        Upload a PDF document to create your
        searchable knowledge base and start
        asking questions.
        </p>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 20. FOOTER
# =========================================================

st.markdown("""
<br>

<p style="text-align:center;color:#667085;font-size:13px;">

    DocuMind AI | Built with Streamlit, FAISS,
    Sentence Transformers and Groq

</p>

""", unsafe_allow_html=True)
