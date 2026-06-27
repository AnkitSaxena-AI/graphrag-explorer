"""Prompt templates for extraction, community summarisation and answering.

Kept in one module so the wording is easy to audit and tune. The extraction
prompt is the heart of GraphRAG: it turns prose into (entity, relation,
entity) triples plus short entity descriptions.
"""
from __future__ import annotations

# --------------------------------------------------------------------------
# 1. Triple / entity extraction
# --------------------------------------------------------------------------
EXTRACTION_SYSTEM = (
    "You are an information-extraction engine that turns text into a knowledge "
    "graph. You are precise, you never invent facts that are not in the text, "
    "and you always reply with a single valid JSON object and nothing else."
)

EXTRACTION_TEMPLATE = """Extract a knowledge graph from the passage below.

Return a JSON object with exactly two keys:
- "entities": a list of objects, each {{"name": str, "type": str, "description": str}}
- "relationships": a list of objects, each {{"source": str, "relation": str, "target": str, "description": str}}

Rules:
- Only use information stated in the passage. Do not add outside knowledge.
- "type" is a short category such as Person, Organization, Technology, Mission,
  Concept, Place, Award, Molecule, Model.
- "relation" is a short verb phrase, e.g. "founded", "developed", "led",
  "won", "is part of", "predicts", "uses".
- Use the most complete proper name for each entity (e.g. "Jennifer Doudna",
  not "Doudna"). Be consistent so the same entity has the same name everywhere.
- "description" is one concise factual clause grounded in the passage.
- Aim for the salient entities and relationships, not every trivial mention.

Passage (from document "{title}"):
\"\"\"
{text}
\"\"\"

JSON:"""


# --------------------------------------------------------------------------
# 2. Community summarisation (optional, GraphRAG "global" view)
# --------------------------------------------------------------------------
COMMUNITY_SUMMARY_TEMPLATE = """You are summarising one community of a knowledge graph.
Write 2-3 sentences describing what connects these entities and what the
community is about. Be factual and use only the information given.

Entities:
{entities}

Relationships:
{relationships}

Summary:"""


# --------------------------------------------------------------------------
# 3. Answering with the assembled graph context
# --------------------------------------------------------------------------
ANSWER_SYSTEM = (
    "You are a meticulous research assistant. You answer strictly from the "
    "provided knowledge-graph context. You cite the source passages you use "
    "with their [S#] markers. If the context does not contain the answer, you "
    "say so plainly instead of guessing."
)

ANSWER_TEMPLATE = """Answer the question using ONLY the context below, which was
retrieved from a knowledge graph (entities, the relationships connecting them,
and the source passages they came from).

When a fact comes from a source passage, cite it inline with its marker, e.g.
"... won the Nobel Prize [S2]." Prefer to explain the *chain* of relationships
when the question requires connecting several entities (multi-hop reasoning).
End with a one-line "Reasoning path:" naming the entities you traversed.

# Question
{question}

# Knowledge-graph context
{context}

# Answer"""
