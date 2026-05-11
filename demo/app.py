import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from framework import WebMindPipeline
import json

st.set_page_config(page_title="WebMind", page_icon="🧠", layout="wide")

# ---- Custom CSS ----
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=IBM+Plex+Sans:wght@300;400;600&display=swap');
* { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace; }
.metric-card { background: #0f1117; border: 1px solid #333; border-radius: 8px; padding: 1rem; }
.result-box { background: #1a1a2e; border-left: 3px solid #4ade80; padding: 1rem; border-radius: 0 8px 8px 0; }
</style>
""", unsafe_allow_html=True)

st.title("🧠 WebMind")
st.caption("Supports website URLs, PDF uploads, image OCR, structured extraction, summarisation, and Q&A.")

st.markdown("""
**Use cases:**
- Load a webpage URL or upload a PDF/image file
- Extract structured data with flexible JSON schemas
- Generate short/medium/long summaries
- Ask questions over the loaded content
""")

# ---- State ----
if "pipeline" not in st.session_state:
    st.session_state.pipeline = WebMindPipeline()
if "loaded" not in st.session_state:
    st.session_state.loaded = False
if "meta" not in st.session_state:
    st.session_state.meta = None

# ---- Sidebar: Content Loader ----
with st.sidebar:
    st.header("⚙️ Load Content")
    st.markdown("Load a webpage URL, PDF, or image, then extract, summarise, and ask questions.")

    st.subheader("1) Load from URL")
    url = st.text_input("🔗 URL or PDF link", placeholder="https://example.com/article-or-file.pdf")
    if st.button("🚀 Load & Index URL", use_container_width=True):
        if url:
            with st.spinner("Fetching & indexing URL..."):
                try:
                    meta = st.session_state.pipeline.load_url(url)
                    st.session_state.loaded = True
                    st.session_state.meta = meta
                    st.success("✅ URL loaded!")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("Enter a URL or PDF link first.")

    st.markdown("---")
    st.subheader("2) Upload a PDF or image")
    uploaded_file = st.file_uploader("📁 Choose file", type=["pdf", "png", "jpg", "jpeg", "bmp", "tiff"], help="Upload a PDF/Image for extraction and Q&A.")
    if st.button("📤 Upload & Index File", use_container_width=True):
        if uploaded_file is not None:
            with st.spinner("Uploading & indexing file..."):
                try:
                    data = uploaded_file.read()
                    meta = st.session_state.pipeline.load_file(uploaded_file.name, data)
                    st.session_state.loaded = True
                    st.session_state.meta = meta
                    st.success("✅ File loaded!")
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.warning("Please select a file first.")

    st.markdown("---")
    if st.session_state.loaded and st.session_state.meta:
        m = st.session_state.meta
        st.markdown("### Loaded content")
        st.info(f"**Title:** {m['title']}\n\n**Source:** {m.get('source', 'URL')}\n\n**Words:** {m['word_count']:,}\n\n**Method:** {m['fetch_method']}\n\n**Time:** {m['fetch_time_s']}s")
        if m['fetch_method'] in ['pdf', 'image']:
            st.caption("PDF/image content is loaded and ready for extraction, summary, and Q&A.")

# ---- Main Tabs ----
tab1, tab2, tab3 = st.tabs(["📤 Extraction", "📝 Summarisation", "💬 Q&A"])

if st.session_state.loaded and st.session_state.meta:
    content_meta = st.session_state.meta
    st.markdown("---")
    st.markdown("### Loaded content")
    st.markdown(f"**Title:** {content_meta['title']}  \n**Source:** {content_meta.get('source', 'URL')}  \n**Words:** {content_meta['word_count']:,}  \n**Method:** `{content_meta['fetch_method']}`")
    with st.expander("Preview loaded text", expanded=False):
        st.write(st.session_state.pipeline._current_content.clean_text[:2000] + ("..." if len(st.session_state.pipeline._current_content.clean_text) > 2000 else ""))

# ---- Tab 1: Extraction ----
with tab1:
    st.subheader("Structured Information Extraction")
    st.markdown("Define a JSON schema and WebMind will extract matching fields from the currently loaded content.")
    
    schema_presets = {
        "Article": '{"title": "", "author": "", "date": "", "main_topic": "", "key_points": [], "organizations_mentioned": []}',
        "Product": '{"product_name": "", "price": "", "features": [], "specifications": {}, "availability": ""}',
        "Research Paper": '{"title": "", "authors": [], "abstract": "", "methodology": "", "findings": [], "limitations": ""}',
        "Custom": '{}'
    }
    
    preset = st.selectbox("Schema Preset", list(schema_presets.keys()))
    schema_str = st.text_area("JSON Schema", value=schema_presets[preset], height=150)
    
    if st.button("⚡ Extract", type="primary"):
        if not st.session_state.loaded:
            st.warning("Load content first!")
        else:
            try:
                schema = json.loads(schema_str)
                with st.spinner("Extracting..."):
                    result = st.session_state.pipeline.extract(schema)
                st.markdown("**Extracted Data:**")
                st.json(result)
            except json.JSONDecodeError:
                st.error("Invalid JSON schema")
            except Exception as e:
                st.error(str(e))

# ---- Tab 2: Summarisation ----
with tab2:
    st.subheader("Multi-Strategy Summarisation")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        strategy = st.selectbox("Strategy", ["hierarchical", "abstractive", "query_focused"])
    with col2:
        length = st.selectbox("Length", ["short", "medium", "long"])
    with col3:
        query_focus = st.text_input("Query Focus (optional)")
    
    st.info("""
    - **Hierarchical**: Map-reduce over chunks - best for long documents  
    - **Abstractive**: Single-pass - best for short articles  
    - **Query-focused**: Targeted summary around your specific question
    """)
    
    if st.button("📝 Summarise", type="primary"):
        if not st.session_state.loaded:
            st.warning("Load content first!")
        else:
            with st.spinner("Summarising..."):
                result = st.session_state.pipeline.summarise(
                    strategy=strategy,
                    query=query_focus if query_focus else None,
                    length=length
                )
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Source Words", f"{result['source_words']:,}")
            col2.metric("Summary Words", f"{result['summary_words']}")
            col3.metric("Compression", f"{result['compression_ratio']}x")
            
            st.markdown("---")
            st.markdown("**Summary:**")
            st.markdown(f"> {result['summary']}")

# ---- Tab 3: Q&A ----
with tab3:
    st.subheader("Retrieval-Augmented Q&A")
    st.markdown("Ask any question about the loaded content. WebMind retrieves relevant passages and generates grounded answers.")
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    if question := st.chat_input("Ask a question about the content..."):
        if not st.session_state.loaded:
            st.warning("Load content first!")
        else:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            
            with st.chat_message("assistant"):
                with st.spinner("Searching & answering..."):
                    result = st.session_state.pipeline.ask(question)
                
                st.markdown(result["answer"])
                num_passages = result.get("num_passages", len(result.get("retrieved_passages", [])))
                with st.expander(f"🔍 Retrieved {num_passages} passages"):
                    retrieved = result.get("retrieved_passages", [])
                    if retrieved:
                        for i, p in enumerate(retrieved):
                            st.markdown(f"**Passage {i+1}** (score: `{p['score']}`)")
                            st.caption(p["text"])
                    else:
                        st.write("No passages were retrieved from the current document.")
            
            st.session_state.chat_history.append({
                "role": "assistant", "content": result["answer"]
            })