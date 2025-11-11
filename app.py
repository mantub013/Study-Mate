import streamlit as st
import fitz  # PyMuPDF
import re
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

st.title("StudyMate: AI-Powered PDF Q&A System with History and Download")

def chunk_text(text, max_chunk_size=500):
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    current_chunk = ""
    for para in paragraphs:
        if len(current_chunk) + len(para) < max_chunk_size:
            current_chunk += para + "\n"
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para + "\n"
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

def split_into_chunks(text, max_len=500):
    paragraphs = text.split('\n')
    chunks = []
    current_chunk = ""
    for para in paragraphs:
        if len(current_chunk) + len(para) < max_len:
            current_chunk += para + "\n"
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para + "\n"
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# Initialize session state for Q&A history
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

# Load models
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-base")
summarizer = pipeline("summarization")

uploaded_files = st.file_uploader("Upload one or more PDF files", type="pdf", accept_multiple_files=True)

if uploaded_files:
    all_text = ""
    for uploaded_file in uploaded_files:
        st.header(f"Extracted text from {uploaded_file.name}:")
        pdf_document = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        text = ""
        for page_num in range(pdf_document.page_count):
            page = pdf_document.load_page(page_num)
            text += page.get_text()
        st.text_area("PDF Text", text, height=300)
        all_text += text + "\n"

    # Summarization 
    if st.button("Generate Summary"):
        small_chunks = split_into_chunks(all_text, max_len=500)[:5]
        summaries = []
        try:
            for chunk in small_chunks:
                input_len = len(chunk.split())
                max_len = min(150, max(20, input_len // 2))
                summary = summarizer(chunk, max_length=max_len, min_length=20, do_sample=False)[0]['summary_text']
                summaries.append(summary)
        except KeyboardInterrupt:
            st.warning("Summarization interrupted by user.")
        combined_summary = " ".join(summaries)
        st.markdown("### Document Summary")
        st.write(combined_summary)

    # Chunk and index text
    chunks = chunk_text(all_text)
    st.write(f"Total chunks created: {len(chunks)}")

    embeddings = model.encode(chunks, convert_to_numpy=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    st.success("Text chunks indexed for semantic search!")

    query = st.text_input("Ask a question about your uploaded documents:")

    if query:
        query_embedding = model.encode([query], convert_to_numpy=True)
        k = 3
        distances, indices = index.search(query_embedding, k)
        relevant_chunks = [chunks[idx] for idx in indices[0]]

        def generate_answer(question, context_chunks):
            context = "\n".join(context_chunks)
            prompt = f"Question: {question}\nContext: {context}\nAnswer:"
            result = qa_pipeline(prompt, max_length=200, do_sample=False)
            return result[0]['generated_text']

        answer = generate_answer(query, relevant_chunks)
        st.markdown("### Answer:")
        st.write(answer)

        # Save Q&A to history
        st.session_state.qa_history.append({"question": query, "answer": answer})

        with st.expander("Show supporting chunks"):
            for chunk in relevant_chunks:
                st.markdown(f"> {chunk}")

    # Display Q&A history
    if st.session_state.qa_history:
        st.markdown("---")
        st.header("Your Previous Q&A History")
        for i, qa in enumerate(st.session_state.qa_history[::-1], 1):  # reverse to show latest first
            st.markdown(f"**Q{i}:** {qa['question']}")
            st.markdown(f"**A{i}:** {qa['answer']}")

        # Download transcript button
        transcript_text = "\n\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in st.session_state.qa_history])
        st.download_button("Download Q&A Transcript as Text", data=transcript_text, file_name="qa_transcript.txt")
