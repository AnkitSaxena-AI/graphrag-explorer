"""GraphRAG Knowledge Explorer -- Streamlit app.

Loads the prebuilt knowledge graph (or rebuilds it from the documents with a
real LLM), then answers multi-hop questions with cited sources and an
interactive sub-graph of exactly the entities used to answer.

Run:  streamlit run app/app.py
"""
from __future__ import annotations

import os
import sys

import streamlit as st
import streamlit.components.v1 as components

# Make the `graphrag` package importable when run as `streamlit run app/app.py`.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Load a local .env if present (no-op on Streamlit Cloud, which uses st.secrets).
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except Exception:
    pass

from graphrag.config import Settings           # noqa: E402
from graphrag.pipeline import GraphRAG, SAMPLE_QUESTIONS   # noqa: E402
from graphrag.llm import get_llm                # noqa: E402
from graphrag import viz                        # noqa: E402

st.set_page_config(page_title="GraphRAG Knowledge Explorer",
                   page_icon="graph", layout="wide")

CACHE_PATH = os.path.join(ROOT, "graph_cache", "graph.json")
CORPUS_DIR = os.path.join(ROOT, "data", "corpus")


# --------------------------------------------------------------------------
# Key handling -- read the server key server-side ONLY (never put it in a
# widget value, or it would be sent to every visitor's browser).
# --------------------------------------------------------------------------
def server_key(provider: str):
    names = {"groq": ["GROQ_API_KEY"],
             "gemini": ["GOOGLE_API_KEY", "GEMINI_API_KEY"]}.get(provider, [])
    for n in names:
        try:
            if n in st.secrets:
                return st.secrets[n]
        except Exception:
            pass
        if os.getenv(n):
            return os.getenv(n)
    return None


@st.cache_resource(show_spinner=False)
def load_graph(embeddings: str, cache_mtime: float):
    settings = Settings.from_env()
    settings.embeddings = embeddings
    rag = GraphRAG(settings).load(CACHE_PATH)
    return rag


@st.cache_data(show_spinner=False)
def full_graph_html(embeddings: str, cache_mtime: float) -> str:
    rag = load_graph(embeddings, cache_mtime)
    return viz.graph_html(rag.kg, height="640px")


def cache_mtime() -> float:
    try:
        return os.path.getmtime(CACHE_PATH)
    except OSError:
        return 0.0


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("GraphRAG Explorer")
st.sidebar.caption("Documents -> knowledge graph -> multi-hop answers.")

provider = st.sidebar.selectbox("LLM provider", ["groq", "gemini"], index=0)
default_model = "llama-3.3-70b-versatile" if provider == "groq" else "gemini-1.5-flash"
model = st.sidebar.text_input("Model", value=default_model)

skey = server_key(provider)
user_key = None
if skey:
    st.sidebar.success("Using the app's configured key.")
else:
    user_key = st.sidebar.text_input(
        f"{provider.upper()} API key", type="password",
        help="Free key: console.groq.com/keys (Groq) or aistudio.google.com (Gemini). "
             "Used only for this session; not stored.")
    st.sidebar.caption("No key? The app still answers **extractively** from the graph.")

embeddings = st.sidebar.selectbox(
    "Embeddings", ["tfidf", "sentence-transformers", "hashing"], index=0,
    help="tfidf is lightweight (default). sentence-transformers is best quality "
         "but downloads a model on first use.")

with st.sidebar.expander("Retrieval settings"):
    max_hops = st.slider("Graph hops", 1, 3, 2)
    seed_entities = st.slider("Seed entities", 2, 12, 6)
    max_chunks = st.slider("Source passages", 2, 12, 8)

st.sidebar.divider()
rebuild = st.sidebar.button("Rebuild graph from documents (LLM)",
                            use_container_width=True,
                            help="Re-extract the graph live with the LLM. Needs a key.")


def make_settings() -> Settings:
    s = Settings.from_env()
    s.provider = provider
    s.groq_model = model if provider == "groq" else s.groq_model
    s.gemini_model = model if provider == "gemini" else s.gemini_model
    s.embeddings = embeddings
    s.max_hops = max_hops
    s.seed_entities = seed_entities
    s.max_context_chunks = max_chunks
    return s


def resolve_llm(settings):
    key = skey or (user_key or None)
    if not key:
        return None
    try:
        return get_llm(settings, key)
    except Exception as exc:
        st.sidebar.error(f"LLM init failed: {exc}")
        return None


# --------------------------------------------------------------------------
# Build / load the graph
# --------------------------------------------------------------------------
settings = make_settings()

if rebuild:
    llm = resolve_llm(settings)
    if llm is None:
        st.sidebar.error("A valid API key is required to rebuild from documents.")
    else:
        with st.spinner("Extracting a fresh knowledge graph with the LLM..."):
            prog = st.sidebar.progress(0.0, text="Extracting...")

            def _cb(i, total, chunk):
                prog.progress(min(1.0, (i + 1) / max(total, 1)),
                              text=f"Extracting chunk {i + 1}/{total}")

            rag = GraphRAG(settings, llm=llm).build(CORPUS_DIR, progress=_cb)
            rag.save(CACHE_PATH)
            prog.empty()
        load_graph.clear()
        full_graph_html.clear()
        st.success("Rebuilt the graph from the documents and refreshed the cache.")

rag = load_graph(settings.embeddings, cache_mtime())
# Apply current retrieval settings + attach the chosen LLM to the loaded graph.
rag.settings.max_hops = settings.max_hops
rag.settings.seed_entities = settings.seed_entities
rag.settings.max_context_chunks = settings.max_context_chunks
rag.llm = resolve_llm(settings)

stats = rag.stats()


# --------------------------------------------------------------------------
# Header + metrics
# --------------------------------------------------------------------------
st.title("GraphRAG Knowledge Explorer")
st.caption("A knowledge-graph RAG over a bundled corpus on **space exploration, "
           "biotechnology & genetics, and artificial intelligence** -- built to "
           "answer *multi-hop* questions that bridge the three domains.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Entities", stats.get("entities", 0))
c2.metric("Relations", stats.get("relations", 0))
c3.metric("Communities", stats.get("communities", 0))
c4.metric("Documents", stats.get("documents", 0))
c5.metric("Chunks", stats.get("chunks", 0))

tab_ask, tab_graph, tab_about = st.tabs(["Ask", "Knowledge graph", "How it works"])


# --------------------------------------------------------------------------
# Ask tab
# --------------------------------------------------------------------------
with tab_ask:
    st.subheader("Ask a multi-hop question")
    st.write("Try one of these (each requires connecting several entities):")
    cols = st.columns(2)
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if cols[i % 2].button(q, key=f"sample_{i}", use_container_width=True):
            st.session_state["question"] = q

    question = st.text_input("Your question",
                             value=st.session_state.get("question", ""),
                             placeholder="e.g. How is the lab behind AlphaGo connected to biology?")
    go = st.button("Answer", type="primary")

    if go and question.strip():
        with st.spinner("Retrieving sub-graph and composing the answer..."):
            result = rag.retrieve(question)
            ans = rag.query(question)

        if ans.is_fallback:
            st.info("No LLM key configured -- showing an **extractive** answer "
                    "assembled from the graph. Add a key in the sidebar for a "
                    "fully written answer.")
        else:
            st.caption(f"Answered by `{ans.provider}` - grounded in the retrieved sub-graph")
        st.markdown(ans.text)

        st.markdown("#### Sub-graph used to answer")
        st.caption("Red = seed entities matched to your question; the rest were "
                   "reached by graph traversal.")
        sub_html = viz.graph_html(rag.kg, nodes=result.nodes, seeds=result.seeds,
                                  height="520px")
        components.html(sub_html, height=540, scrolling=False)

        if result.paths:
            with st.expander("Reasoning paths (multi-hop chains)", expanded=True):
                for p in result.display_paths(rag.kg)[:8]:
                    st.markdown(f"- {p}")

        with st.expander(f"Retrieved entities & relationships "
                         f"({len(result.nodes)} entities, {len(result.edges)} relations)"):
            st.markdown("**Entities**")
            st.write(", ".join(rag.kg.display(k) for k in result.nodes))
            st.markdown("**Relationships**")
            for s, t, d in result.edges[:60]:
                st.markdown(f"- {rag.kg.display(s)} - *{d.get('relation','')}* -> "
                            f"{rag.kg.display(t)}")

        with st.expander(f"Cited sources ({len(result.sources)})"):
            for s in result.sources:
                st.markdown(f"**[{s.cite}] {s.title}**")
                st.caption(" ".join(s.text.split()))
    elif go:
        st.warning("Please type a question.")


# --------------------------------------------------------------------------
# Graph tab
# --------------------------------------------------------------------------
with tab_graph:
    st.subheader("The full knowledge graph")
    st.caption("Nodes are entities (coloured by community); edges are the "
               "relationships extracted from the documents. Drag, zoom and hover.")
    components.html(full_graph_html(settings.embeddings, cache_mtime()), height=660)


# --------------------------------------------------------------------------
# About tab
# --------------------------------------------------------------------------
with tab_about:
    st.markdown(
        """
### How GraphRAG works here

1. **Extract** -- each document chunk is sent to an LLM that returns
   `(entity, relation, entity)` triples plus short entity descriptions.
2. **Build** -- triples are merged into a **NetworkX** knowledge graph; duplicate
   entities are normalised into one node, and **Louvain** community detection
   groups related entities.
3. **Retrieve (hybrid)** -- your question seeds entities by **vector similarity**
   *and* **name match**, then the graph is **traversed** (k-hop neighbourhood +
   shortest paths between seeds) to gather the connected entities, relationships
   and their **source passages**.
4. **Answer** -- the assembled sub-graph context is handed to the LLM, which
   answers with inline **[S#] citations** and a reasoning path. The exact
   sub-graph used is highlighted above.

**Why a graph?** Vanilla RAG retrieves isolated passages and struggles to
*connect* facts across documents. The graph makes those connections explicit,
so questions that need several hops -- e.g. *"how is the lab behind AlphaGo
connected to biology?"* -- can be answered by **following edges**.

The bundled corpus is a small, self-contained set of factual notes so the repo
runs anywhere. Provider is **configurable** (Groq by default; Gemini fallback);
embeddings default to lightweight **TF-IDF**, with **sentence-transformers**
available for higher-quality semantic seeding.
        """)
    st.caption("Built by Ankit Saxena - GenAI portfolio project #2")
