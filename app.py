import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

st.set_page_config(page_title="AI Knowledge Engine", page_icon="🧠", layout="wide")

st.markdown("""
<style>
body {
    background-color: #f8fafc;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
h1 {
    font-size: 2.8rem;
    font-weight: 700;
    color: #1e293b;
}
.subtitle {
    color: #64748b;
    font-size: 1.1rem;
}
.answer-box {
    padding: 20px;
    border-radius: 16px;
    background: white;
    border: 1px solid #e2e8f0;
    box-shadow: 0 10px 25px rgba(0,0,0,0.05);
}
.stTextInput>div>div>input {
    border-radius: 14px;
    padding: 12px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1> AI Knowledge Search Engine</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Upload documents. Ask questions. Get intelligent answers instantly.</div>", unsafe_allow_html=True)

st.divider()

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ---------- SIDEBAR ----------
with st.sidebar:
    st.header(" Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True
    )

    st.markdown("---")
    st.markdown("### ⚙ Tech Stack")
    st.write("• Sentence Transformers")
    st.write("• FAISS Vector DB")
    st.write("• Streamlit UI")

# ---------- PROCESS FILES ----------
all_chunks = []

if uploaded_files:
    for uploaded_file in uploaded_files:
        reader = PdfReader(uploaded_file)
        full_text = ""

        for page in reader.pages:
            text = page.extract_text()
            if text:
                full_text += text.replace("\n", " ")

        chunk_size = 300
        chunks = [full_text[i:i+chunk_size] for i in range(0, len(full_text), chunk_size)]
        all_chunks.extend(chunks)

    st.success(f"{len(uploaded_files)} document(s) ready for search 🚀")

    embeddings = model.encode(all_chunks)
    embedding_array = np.array(embeddings)

    dimension = embedding_array.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_array)

    st.divider()
    st.subheader(" Ask a Question")

    query = st.text_input("Type your question and press Enter")

    if query:
        query_embedding = model.encode([query])
        distances, indices = index.search(np.array(query_embedding), 1)

        best_index = indices[0][0]
        score = distances[0][0]
        confidence = round(100 - score, 2)

        st.markdown("###  AI Answer")
        st.markdown(f"""
        <div class="answer-box">
        {all_chunks[best_index]}
        </div>
        """, unsafe_allow_html=True)

        st.markdown("###  Confidence Score")
        st.progress(min(int(confidence),100))
        st.write(f"{confidence}% match")

else:
    st.info("Upload PDF files from the sidebar to begin.")