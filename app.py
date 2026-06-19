import streamlit as st
import tempfile
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.rag_pipeline import RAGPipeline

st.set_page_config(
    page_title="PDF Document Q&A",
    page_icon="📄",
    layout="wide",
)

st.markdown("""
<style>
.confidence-high { color: #22c55e; font-weight: 600; }
.confidence-med  { color: #f59e0b; font-weight: 600; }
.confidence-low  { color: #ef4444; font-weight: 600; }
.source-card {
    background: #1e293b; border-radius: 8px;
    padding: 10px 14px; margin: 6px 0;
    border-left: 3px solid #3b82f6;
    font-size: 0.85rem;
}
.escalate-box {
    background: #fef2f2; border: 1px solid #fca5a5;
    border-radius: 8px; padding: 14px; color: #b91c1c;
}
.answer-box {
    background: #f0fdf4; border: 1px solid #86efac;
    border-radius: 8px; padding: 16px; color: #14532d;
    line-height: 1.7;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    return RAGPipeline(persist_dir="./chroma_db")


pipeline = load_pipeline()

st.title("📄 PDF Document Q&A")
st.caption("RAG pipeline with source citations · Powered by Claude API + ChromaDB")

col_left, col_right = st.columns([1, 2], gap="large")

with col_left:
    st.subheader("📁 Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload engineering drawings, legal docs, manuals — any PDF",
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            with st.spinner(f"Indexing {uploaded_file.name}..."):
                result = pipeline.ingest(tmp_path)
                os.unlink(tmp_path)
            if result["chunks_added"] > 0:
                st.success(
                    f"✅ **{result['file']}**\n"
                    f"{result['pages']} pages · {result['chunks_added']} chunks indexed"
                )
            else:
                st.info(f"ℹ️ **{result['file']}** already indexed")

    st.divider()
    st.subheader("📚 Indexed Documents")
    sources = pipeline.store.list_sources()
    total = pipeline.store.get_document_count()

    if sources:
        st.caption(f"{total} total chunks across {len(sources)} document(s)")
        for source in sources:
            col_s, col_d = st.columns([4, 1])
            with col_s:
                st.markdown(f"📄 `{source}`")
            with col_d:
                if st.button("🗑", key=f"del_{source}", help=f"Remove {source}"):
                    deleted = pipeline.store.delete_source(source)
                    st.success(f"Removed {deleted} chunks")
                    st.rerun()
    else:
        st.info("No documents indexed yet. Upload PDFs above.")

with col_right:
    st.subheader("💬 Ask a Question")

    question = st.text_area(
        "Your question",
        placeholder=(
            "e.g. What is the tensile strength of material used in section 3?\n"
            "e.g. What are the payment terms in clause 5?"
        ),
        height=100,
    )

    col_btn, col_k = st.columns([2, 1])
    with col_btn:
        ask_btn = st.button("🔍 Ask", type="primary", use_container_width=True)
    with col_k:
        top_k = st.selectbox("Top K chunks", [3, 4, 5, 6], index=1)

    if ask_btn and question.strip():
        with st.spinner("Retrieving and generating answer..."):
            pipeline.store.query.__defaults__ = (top_k,)
            result = pipeline.query(question)

        st.divider()

        conf = result["confidence"]
        if conf >= 0.65:
            conf_class = "confidence-high"
            conf_label = "High"
        elif conf >= 0.35:
            conf_class = "confidence-med"
            conf_label = "Medium"
        else:
            conf_class = "confidence-low"
            conf_label = "Low"

        col_c1, col_c2, col_c3 = st.columns(3)
        with col_c1:
            st.metric("Confidence", f"{int(conf * 100)}%")
        with col_c2:
            st.metric("Sources Found", len(result["sources"]))
        with col_c3:
            st.metric("Escalate?", "Yes ⚠️" if result["escalate"] else "No ✅")

        st.divider()

        if result["escalate"]:
            st.markdown(
                f'<div class="escalate-box">⚠️ <strong>Low confidence — escalation recommended</strong><br><br>'
                f'{result["answer"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown("**Answer**")
            st.markdown(
                f'<div class="answer-box">{result["answer"]}</div>',
                unsafe_allow_html=True,
            )

        if result["sources"]:
            st.divider()
            st.markdown("**📎 Source Citations**")
            for src in result["sources"]:
                rel_pct = int(src["relevance"] * 100)
                st.markdown(
                    f'<div class="source-card">'
                    f'📄 <strong>{src["file"]}</strong> · Page {src["page"]} · '
                    f'Relevance: {rel_pct}%'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        with st.expander("🔍 View raw retrieved chunks"):
            for i, chunk in enumerate(result["retrieved_chunks"], 1):
                st.markdown(f"**Chunk {i}** — `{chunk['source']}` p.{chunk['page']} ({int(chunk['similarity']*100)}%)")
                st.text(chunk["text"][:400] + "..." if len(chunk["text"]) > 400 else chunk["text"])
                st.divider()

    elif ask_btn:
        st.warning("Please enter a question.")
