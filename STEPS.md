# STEPS — run, test, push and deploy

A short, ordered checklist to take this repo from clone to live demo.

## 1. Get a free Groq key (no credit card)
- Go to https://console.groq.com/keys and create a key.
- The app also works with **no key** (extractive answers from the graph), but a
  key gives fully written, cited answers.

## 2. Run it locally (Windows)
```powershell
cd C:\Users\DrAnk\Music\Ankit_Saxena_GraphRAG_Explorer
python -m venv .venv
# PowerShell blocks .venv\Scripts\Activate — skip activation and call python directly:
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env        # then open .env and paste your GROQ_API_KEY
.venv\Scripts\python.exe -m streamlit run app/app.py
```
The app opens in your browser. The knowledge graph loads instantly from the
prebuilt `graph_cache/graph.json`.

## 3. Try it + capture screenshots
- On the **Ask** tab, click a sample question (e.g. *"Trace a path from deep
  learning to the Mars rover Perseverance"*) → read the answer, the reasoning
  path, and the highlighted sub-graph.
- On the **Knowledge graph** tab, drag/zoom the full network.
- Save two screenshots into `assets/`:
  - `screenshot_answer.png` (an answer + its sub-graph)
  - `screenshot_graph.png` (the full graph)
  Then reference them in the README Demo section (placeholders are already there).

## 4. (Optional) Rebuild the graph live with the LLM
Click **"Rebuild graph from documents (LLM)"** in the sidebar. This re-runs the
real extraction (chunk → LLM triples → graph) and overwrites the cache. Proves
the pipeline is real, not hard-coded.

## 5. (Optional) Run the offline tests
```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q          # expect 13 passed
```

## 6. Push to GitHub (tokenless, via GitHub Desktop)
1. On github.com create an **empty** public repo named **`graphrag-explorer`**
   and **set the Description at creation** (api.github.com can't be reached from
   the sandbox, so do it in the browser):
   > *Graph-based RAG: documents → LLM-extracted knowledge graph → multi-hop, cited answers with an interactive network view. LangChain + NetworkX + Streamlit.*
2. In **GitHub Desktop**: Clone the empty repo into
   `C:\Users\DrAnk\Music\graphrag-explorer`.
3. Copy the project files into that clone — **exclude `.env` and `.venv`**.
4. Commit ("Initial commit — GraphRAG Knowledge Explorer") → **Publish branch**.

## 7. Deploy on Streamlit Community Cloud
- https://share.streamlit.io → New app → pick `graphrag-explorer`, main file
  **`app/app.py`**.
- **Advanced → Secrets**, add:
  ```toml
  GROQ_API_KEY = "your_groq_key_here"
  ```
- Deploy. First build is quick because `requirements.txt` is lean (no torch).
- Put the live URL in the README's **Live demo** badge.

## 8. Add GitHub "About" topics
Click the gear next to **About** and add:
`graphrag, knowledge-graph, rag, retrieval-augmented-generation, langchain, llm,
networkx, streamlit, generative-ai, groq, nlp, multi-hop-qa`

## Security
- Your `.env` is gitignored — never commit it.
- If a key was ever pasted publicly, rotate it at console.groq.com.
- The app reads the key **server-side only** and never sends it to the browser.
