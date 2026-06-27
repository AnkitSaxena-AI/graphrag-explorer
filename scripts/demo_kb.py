"""Deterministic offline 'LLM' for building the shipped demo graph cache.

This is NOT the real model -- it is a stub that returns canned triples for the
bundled corpus so the graph can be built with no API key and no network (the
same offline-stub technique used to test the agent loop). It lets us ship a
prebuilt graph_cache/ so the app and the live demo start instantly, and it
lets the offline test exercise the real extraction -> graph -> retrieval code.

Rebuilding with a real key (the Streamlit "Rebuild" button, or
``GraphRAG(...).build()``) runs live LLM extraction instead of this stub.

The facts below are drawn from the same sources as the corpus text.
"""
from __future__ import annotations

import json
from typing import List, Tuple

# (name, type, description)
ENTITIES: List[Tuple[str, str, str]] = [
    # --- Space ---
    ("NASA", "Organization", "The civilian space agency of the United States, founded in 1958."),
    ("Jet Propulsion Laboratory", "Organization", "NASA centre managed by Caltech that builds robotic spacecraft and Mars rovers."),
    ("ESA", "Organization", "The European Space Agency, an intergovernmental organisation founded in 1975."),
    ("Roscosmos", "Organization", "Russia's state space corporation, successor to the Soviet space program."),
    ("Soviet space program", "Organization", "Space program that launched the first satellite and the first human into space."),
    ("Sputnik", "Mission", "The first artificial satellite, launched by the Soviet Union in 1957."),
    ("Yuri Gagarin", "Person", "Soviet cosmonaut, the first human in space in 1961."),
    ("SpaceX", "Organization", "Private American aerospace company founded by Elon Musk in 2002."),
    ("Elon Musk", "Person", "Entrepreneur who founded SpaceX."),
    ("Falcon 9", "Technology", "Reusable rocket built by SpaceX."),
    ("Crew Dragon", "Spacecraft", "SpaceX spacecraft that carries astronauts to the ISS."),
    ("Commercial Crew Program", "Program", "NASA program contracting private companies to carry astronauts."),
    ("International Space Station", "Place", "Orbiting laboratory operated by an international partnership."),
    ("Soyuz", "Spacecraft", "Russian spacecraft that carried crews to the ISS."),
    ("JAXA", "Organization", "The Japanese space agency, an ISS partner."),
    ("Canadian Space Agency", "Organization", "Canada's space agency, an ISS partner."),
    ("EMBL", "Organization", "The European Molecular Biology Laboratory."),
    # --- Human spaceflight ---
    ("Apollo program", "Program", "NASA program that landed humans on the Moon."),
    ("Apollo 11", "Mission", "The 1969 mission that first landed humans on the Moon."),
    ("Moon", "Place", "Earth's natural satellite, target of the Apollo and Artemis programs."),
    ("Neil Armstrong", "Person", "First person to walk on the Moon."),
    ("Buzz Aldrin", "Person", "Second person to walk on the Moon, on Apollo 11."),
    ("Saturn V", "Technology", "The rocket that launched the Apollo missions."),
    ("Wernher von Braun", "Person", "Engineer who directed the design of the Saturn V rocket."),
    ("Space Shuttle", "Spacecraft", "NASA's reusable spacecraft, flown 1981-2011."),
    ("Artemis program", "Program", "NASA program to return humans to the Moon and on to Mars."),
    ("Space Launch System", "Technology", "The rocket used by the Artemis program."),
    ("Orion", "Spacecraft", "The crew spacecraft of the Artemis program."),
    # --- Mars ---
    ("Mars", "Place", "The fourth planet, explored by NASA rovers."),
    ("Sojourner", "Spacecraft", "The first Mars rover, part of Mars Pathfinder (1997)."),
    ("Spirit", "Spacecraft", "NASA Mars rover that searched for past water."),
    ("Opportunity", "Spacecraft", "NASA Mars rover that operated for nearly fifteen years."),
    ("Curiosity", "Spacecraft", "Car-sized NASA rover that landed in Gale Crater in 2012."),
    ("Perseverance", "Spacecraft", "NASA rover that landed in Jezero Crater in 2021."),
    ("Ingenuity", "Spacecraft", "Helicopter that achieved the first powered flight on another planet."),
    ("AutoNav", "Technology", "Autonomous navigation software that lets Mars rovers drive themselves."),
    ("biosignatures", "Concept", "Chemical traces of life that Mars instruments search for."),
    # --- DNA / genome ---
    ("DNA", "Molecule", "The molecule that stores genetic information."),
    ("James Watson", "Person", "Co-described the double helix structure of DNA in 1953."),
    ("Francis Crick", "Person", "Co-described the double helix structure of DNA in 1953."),
    ("double helix", "Concept", "The twisted-ladder structure of DNA."),
    ("Rosalind Franklin", "Person", "Produced the X-ray image Photo 51 that revealed DNA's structure."),
    ("Maurice Wilkins", "Person", "Shared the 1962 Nobel Prize for DNA structure."),
    ("Photo 51", "Concept", "The X-ray diffraction image of DNA taken by Rosalind Franklin."),
    ("Human Genome Project", "Program", "International effort to sequence all human DNA (1990-2003)."),
    ("Francis Collins", "Person", "Geneticist who led the public Human Genome Project."),
    ("Craig Venter", "Person", "Led the private Celera Genomics genome effort."),
    ("Celera Genomics", "Organization", "Private company that raced to sequence the human genome."),
    ("messenger RNA", "Molecule", "Molecule that carries genetic instructions to build proteins."),
    ("proteins", "Molecule", "Molecules built from genetic instructions that do the work of cells."),
    ("genes", "Concept", "Stretches of DNA that encode proteins."),
    ("bioinformatics", "Concept", "Field combining biology with computer science to analyse genetic data."),
    # --- CRISPR ---
    ("CRISPR", "Technology", "A precise gene-editing technology derived from a bacterial defence system."),
    ("Cas9", "Molecule", "The enzyme that cuts DNA in CRISPR-Cas9."),
    ("Jennifer Doudna", "Person", "Co-developed CRISPR-Cas9 gene editing; based at UC Berkeley."),
    ("Emmanuelle Charpentier", "Person", "Co-developed CRISPR-Cas9 gene editing."),
    ("University of California Berkeley", "Organization", "University where Jennifer Doudna works."),
    ("Feng Zhang", "Person", "Showed CRISPR-Cas9 works in mammalian cells; at the Broad Institute."),
    ("Broad Institute", "Organization", "Research institute of MIT and Harvard."),
    ("guide RNA", "Molecule", "RNA that directs Cas9 to a target DNA sequence."),
    ("sickle cell anemia", "Concept", "Genetic disease targeted by CRISPR therapies."),
    # --- mRNA vaccines ---
    ("Katalin Kariko", "Person", "Pioneered modified mRNA; senior executive at BioNTech."),
    ("Drew Weissman", "Person", "Co-developed the mRNA modification behind mRNA vaccines."),
    ("University of Pennsylvania", "Organization", "Where Kariko and Weissman did their mRNA research."),
    ("BioNTech", "Organization", "Company that partnered with Pfizer on an mRNA COVID-19 vaccine."),
    ("Pfizer", "Organization", "Pharmaceutical company that produced an mRNA vaccine with BioNTech."),
    ("Moderna", "Organization", "Company that developed an mRNA COVID-19 vaccine."),
    ("COVID-19", "Concept", "The disease targeted by the first mRNA vaccines."),
    ("spike protein", "Molecule", "The viral protein encoded by the mRNA vaccines."),
    ("lipid nanoparticles", "Technology", "Fat bubbles that deliver mRNA into cells."),
    ("mRNA vaccine", "Technology", "Vaccine that uses messenger RNA to trigger immunity."),
    # --- AI ---
    ("artificial intelligence", "Concept", "The field of building machines that reason like humans."),
    ("Alan Turing", "Person", "Proposed the Turing Test in 1950."),
    ("Turing Test", "Concept", "A test of whether a machine can think."),
    ("Dartmouth workshop", "Concept", "1956 event that founded the field of artificial intelligence."),
    ("neural network", "Concept", "A model of connected units loosely inspired by the brain."),
    ("perceptron", "Concept", "An early neural network built by Frank Rosenblatt."),
    ("Frank Rosenblatt", "Person", "Built the perceptron in 1958."),
    ("backpropagation", "Concept", "The algorithm used to train multi-layer neural networks."),
    ("deep learning", "Concept", "Machine learning with deep neural networks."),
    ("AlexNet", "Model", "Deep network that won ImageNet in 2012."),
    ("Geoffrey Hinton", "Person", "A godfather of deep learning; co-built AlexNet."),
    ("Ilya Sutskever", "Person", "Co-built AlexNet."),
    ("Alex Krizhevsky", "Person", "Co-built AlexNet."),
    ("ImageNet", "Concept", "Image-recognition competition won by AlexNet."),
    ("Yann LeCun", "Person", "A godfather of deep learning."),
    ("Yoshua Bengio", "Person", "A godfather of deep learning."),
    ("Turing Award", "Award", "Computing's top prize, shared by Hinton, LeCun and Bengio in 2018."),
    ("transformer", "Model", "Architecture introduced in 'Attention Is All You Need'."),
    ("attention", "Concept", "Mechanism at the heart of the transformer."),
    ("Attention Is All You Need", "Concept", "The 2017 Google paper that introduced the transformer."),
    ("Google", "Organization", "Company that introduced the transformer and acquired DeepMind."),
    ("large language models", "Model", "Models built on transformers, trained on huge text corpora."),
    ("BERT", "Model", "Language model built by Google."),
    ("OpenAI", "Organization", "Lab that built the GPT series of models."),
    ("GPT", "Model", "Large language models built by OpenAI."),
    ("DeepMind", "Organization", "AI lab founded in 2010 and acquired by Google in 2014."),
    ("Demis Hassabis", "Person", "Co-founder and CEO of DeepMind."),
    ("Shane Legg", "Person", "Co-founder of DeepMind."),
    ("Mustafa Suleyman", "Person", "Co-founder of DeepMind."),
    ("AlphaGo", "Model", "DeepMind program that beat the Go champion Lee Sedol."),
    ("Lee Sedol", "Person", "Go world champion defeated by AlphaGo in 2016."),
    ("reinforcement learning", "Concept", "Learning by reward, used by AlphaGo."),
    ("machine learning", "Concept", "Algorithms that learn patterns from data."),
    ("computer vision", "Concept", "AI that interprets images, used by rover navigation."),
    # --- AI in science (bridges) ---
    ("AlphaFold", "Model", "DeepMind AI that predicts protein structures from sequence."),
    ("AlphaFold2", "Model", "The version of AlphaFold that won CASP14 in 2020."),
    ("AlphaFold3", "Model", "2024 model predicting how proteins interact with DNA and RNA."),
    ("protein folding", "Concept", "The decades-old problem of predicting a protein's 3D shape."),
    ("CASP14", "Concept", "The 2020 protein-structure-prediction competition AlphaFold2 won."),
    ("John Jumper", "Person", "Led the AlphaFold team at DeepMind."),
    ("David Baker", "Person", "Biochemist who shared the 2024 Nobel Prize in Chemistry."),
    ("Nobel Prize in Chemistry", "Award", "Awarded for CRISPR (2020) and protein structure (2024)."),
    ("Nobel Prize in Physiology or Medicine", "Award", "Awarded for DNA (1962) and mRNA vaccines (2023)."),
    ("AlphaFold Protein Structure Database", "Concept", "Open database of AlphaFold's predicted protein structures."),
    ("Kepler space telescope", "Mission", "NASA telescope used to find exoplanets."),
    ("Kepler-90i", "Place", "Exoplanet discovered with a neural network in 2017."),
    ("exoplanet", "Concept", "A planet orbiting another star."),
]

# (source, relation, target, description)
RELATIONS: List[Tuple[str, str, str, str]] = [
    # Space agencies
    ("Jet Propulsion Laboratory", "is part of", "NASA", "JPL is a NASA centre."),
    ("Jet Propulsion Laboratory", "builds", "Perseverance", "JPL builds NASA's Mars rovers."),
    ("ESA", "collaborates with", "NASA", "ESA partners with NASA on missions."),
    ("Roscosmos", "operates", "Soyuz", "Roscosmos runs the Soyuz spacecraft."),
    ("Roscosmos", "succeeded", "Soviet space program", "Roscosmos is the successor program."),
    ("Soviet space program", "launched", "Sputnik", "First artificial satellite."),
    ("Soviet space program", "launched", "Yuri Gagarin", "First human in space."),
    ("SpaceX", "was founded by", "Elon Musk", "Musk founded SpaceX in 2002."),
    ("SpaceX", "developed", "Falcon 9", "SpaceX's reusable rocket."),
    ("SpaceX", "developed", "Crew Dragon", "SpaceX's crew spacecraft."),
    ("NASA", "contracts", "SpaceX", "Under the Commercial Crew Program."),
    ("Crew Dragon", "launches on", "Falcon 9", "Crew Dragon rides the Falcon 9."),
    ("Crew Dragon", "carries astronauts to", "International Space Station", "Crew Dragon ferries crew to the ISS."),
    ("NASA", "operates", "International Space Station", "NASA is a principal ISS partner."),
    ("Roscosmos", "operates", "International Space Station", "Roscosmos is an ISS partner."),
    ("ESA", "operates", "International Space Station", "ESA is an ISS partner."),
    ("JAXA", "operates", "International Space Station", "JAXA is an ISS partner."),
    ("Canadian Space Agency", "operates", "International Space Station", "Canada is an ISS partner."),
    ("Soyuz", "carried astronauts to", "International Space Station", "Soyuz served the ISS for years."),
    # Human spaceflight
    ("NASA", "ran", "Apollo program", "Apollo was a NASA program."),
    ("Apollo program", "landed humans on", "Moon", "Apollo achieved crewed lunar landings."),
    ("Apollo 11", "landed on", "Moon", "Apollo 11 made the first landing in 1969."),
    ("Neil Armstrong", "first walked on", "Moon", "Armstrong stepped onto the Moon first."),
    ("Buzz Aldrin", "walked on", "Moon", "Aldrin joined Armstrong on the surface."),
    ("Apollo program", "used", "Saturn V", "Saturn V launched the Apollo missions."),
    ("Wernher von Braun", "designed", "Saturn V", "Von Braun directed the Saturn V design."),
    ("NASA", "developed", "Space Shuttle", "The reusable Shuttle flew 1981-2011."),
    ("Space Shuttle", "helped build", "International Space Station", "The Shuttle assembled the ISS."),
    ("NASA", "ran", "Artemis program", "Artemis is NASA's return-to-Moon program."),
    ("Artemis program", "aims to return humans to", "Moon", "Artemis targets the lunar south pole."),
    ("Artemis program", "uses", "Space Launch System", "SLS is the Artemis rocket."),
    ("Artemis program", "uses", "Orion", "Orion carries the Artemis crew."),
    # Mars
    ("Sojourner", "explored", "Mars", "The first rover on Mars, 1997."),
    ("Spirit", "explored", "Mars", "Searched for evidence of past water."),
    ("Opportunity", "explored", "Mars", "Operated nearly fifteen years."),
    ("Curiosity", "explored", "Mars", "Landed in Gale Crater in 2012."),
    ("Perseverance", "explored", "Mars", "Landed in Jezero Crater in 2021."),
    ("Perseverance", "carried", "Ingenuity", "Perseverance delivered the Ingenuity helicopter."),
    ("Perseverance", "uses", "AutoNav", "Perseverance drives itself with AutoNav."),
    ("AutoNav", "uses", "computer vision", "AutoNav detects hazards with vision."),
    ("AutoNav", "uses", "machine learning", "Autonomous driving applies machine learning."),
    ("Perseverance", "searches for", "biosignatures", "Looking for chemical traces of life."),
    ("biosignatures", "relate to", "DNA", "Signs of life connect to DNA and proteins."),
    # DNA / genome
    ("James Watson", "described", "double helix", "Watson co-described DNA's structure."),
    ("Francis Crick", "described", "double helix", "Crick co-described DNA's structure."),
    ("double helix", "is the structure of", "DNA", "The double helix is DNA's shape."),
    ("Rosalind Franklin", "produced", "Photo 51", "Franklin's X-ray image of DNA."),
    ("James Watson", "relied on", "Photo 51", "Photo 51 was key evidence for the helix."),
    ("Maurice Wilkins", "shared", "Nobel Prize in Physiology or Medicine", "Wilkins shared the 1962 prize."),
    ("James Watson", "won", "Nobel Prize in Physiology or Medicine", "Watson shared the 1962 prize."),
    ("genes", "encode", "proteins", "Genes carry instructions for proteins."),
    ("messenger RNA", "carries instructions for", "proteins", "mRNA directs protein building."),
    ("Human Genome Project", "sequenced", "DNA", "It read the entire human genome."),
    ("Francis Collins", "led", "Human Genome Project", "Collins led the public effort."),
    ("Craig Venter", "led", "Celera Genomics", "Venter led the private genome race."),
    ("bioinformatics", "analyses", "DNA", "Bioinformatics studies genetic data."),
    ("bioinformatics", "uses", "machine learning", "ML finds patterns in genomes."),
    # CRISPR
    ("Jennifer Doudna", "developed", "CRISPR", "Doudna co-invented CRISPR-Cas9 editing."),
    ("Emmanuelle Charpentier", "developed", "CRISPR", "Charpentier co-invented CRISPR-Cas9."),
    ("Jennifer Doudna", "works at", "University of California Berkeley", "Doudna's institution."),
    ("Jennifer Doudna", "won", "Nobel Prize in Chemistry", "Doudna won the 2020 chemistry prize."),
    ("Emmanuelle Charpentier", "won", "Nobel Prize in Chemistry", "Charpentier won the 2020 prize."),
    ("Feng Zhang", "works at", "Broad Institute", "Zhang's institution."),
    ("Feng Zhang", "demonstrated", "CRISPR", "Showed CRISPR works in mammalian cells."),
    ("CRISPR", "edits", "DNA", "CRISPR rewrites DNA sequences."),
    ("Cas9", "cuts", "DNA", "The Cas9 enzyme cuts DNA."),
    ("guide RNA", "directs", "Cas9", "Guide RNA targets Cas9 to a sequence."),
    ("CRISPR", "treats", "sickle cell anemia", "CRISPR therapies target this disease."),
    # mRNA
    ("Katalin Kariko", "developed", "messenger RNA", "Kariko pioneered modified mRNA."),
    ("Drew Weissman", "developed", "messenger RNA", "Weissman co-developed the mRNA fix."),
    ("Katalin Kariko", "works at", "University of Pennsylvania", "Where the mRNA work was done."),
    ("Katalin Kariko", "won", "Nobel Prize in Physiology or Medicine", "Kariko won the 2023 prize."),
    ("Drew Weissman", "won", "Nobel Prize in Physiology or Medicine", "Weissman won the 2023 prize."),
    ("Katalin Kariko", "worked at", "BioNTech", "Kariko was a BioNTech executive."),
    ("BioNTech", "partnered with", "Pfizer", "They produced an mRNA vaccine together."),
    ("Pfizer", "produced", "mRNA vaccine", "The Pfizer-BioNTech COVID-19 vaccine."),
    ("Moderna", "developed", "mRNA vaccine", "Moderna's competing mRNA vaccine."),
    ("mRNA vaccine", "targets", "COVID-19", "The first mRNA vaccines fought COVID-19."),
    ("mRNA vaccine", "encodes", "spike protein", "The vaccine codes for the spike protein."),
    ("mRNA vaccine", "uses", "lipid nanoparticles", "Lipid nanoparticles deliver the mRNA."),
    ("messenger RNA", "builds", "proteins", "mRNA instructs cells to build proteins."),
    # AI history
    ("Alan Turing", "proposed", "Turing Test", "Turing proposed the test in 1950."),
    ("Frank Rosenblatt", "built", "perceptron", "Rosenblatt built the perceptron in 1958."),
    ("perceptron", "is a", "neural network", "An early neural network."),
    ("backpropagation", "trains", "neural network", "Backprop trains multi-layer networks."),
    ("AlexNet", "is a", "neural network", "AlexNet is a deep neural network."),
    ("Geoffrey Hinton", "built", "AlexNet", "Hinton co-built AlexNet."),
    ("Ilya Sutskever", "built", "AlexNet", "Sutskever co-built AlexNet."),
    ("Alex Krizhevsky", "built", "AlexNet", "Krizhevsky co-built AlexNet."),
    ("AlexNet", "won", "ImageNet", "AlexNet won the ImageNet competition in 2012."),
    ("Geoffrey Hinton", "won", "Turing Award", "Hinton shared the 2018 Turing Award."),
    ("Yann LeCun", "won", "Turing Award", "LeCun shared the 2018 Turing Award."),
    ("Yoshua Bengio", "won", "Turing Award", "Bengio shared the 2018 Turing Award."),
    ("transformer", "was introduced in", "Attention Is All You Need", "The 2017 paper introduced it."),
    ("Attention Is All You Need", "was published by", "Google", "Google researchers wrote the paper."),
    ("transformer", "uses", "attention", "Attention is the core mechanism."),
    ("large language models", "are built on", "transformer", "LLMs use the transformer architecture."),
    ("Google", "built", "BERT", "BERT is a Google language model."),
    ("OpenAI", "built", "GPT", "GPT is OpenAI's family of models."),
    ("GPT", "is a", "large language models", "GPT models are large language models."),
    ("DeepMind", "was founded by", "Demis Hassabis", "Hassabis co-founded DeepMind."),
    ("DeepMind", "was founded by", "Shane Legg", "Legg co-founded DeepMind."),
    ("DeepMind", "was founded by", "Mustafa Suleyman", "Suleyman co-founded DeepMind."),
    ("Google", "acquired", "DeepMind", "Google bought DeepMind in 2014."),
    ("DeepMind", "built", "AlphaGo", "AlphaGo is a DeepMind program."),
    ("AlphaGo", "defeated", "Lee Sedol", "AlphaGo beat the Go champion in 2016."),
    ("AlphaGo", "uses", "reinforcement learning", "AlphaGo learned by reinforcement."),
    ("AlexNet", "advanced", "deep learning", "AlexNet launched the deep-learning era."),
    # AI in science (the cross-domain bridges)
    ("DeepMind", "built", "AlphaFold", "AlphaFold is a DeepMind system."),
    ("AlphaFold", "predicts", "protein folding", "It predicts 3D protein structure."),
    ("AlphaFold", "predicts structure of", "proteins", "From amino-acid sequence."),
    ("AlphaFold2", "won", "CASP14", "AlphaFold2 won the 2020 competition."),
    ("AlphaFold2", "is a version of", "AlphaFold", "AlphaFold2 is the breakthrough version."),
    ("John Jumper", "led", "AlphaFold", "Jumper led the AlphaFold team."),
    ("Demis Hassabis", "leads", "DeepMind", "Hassabis is DeepMind's CEO."),
    ("AlphaFold", "uses", "attention", "AlphaFold uses attention and transformers."),
    ("AlphaFold", "uses", "deep learning", "AlphaFold is built on deep learning."),
    ("DeepMind", "released", "AlphaFold Protein Structure Database", "Open structures for science."),
    ("AlphaFold Protein Structure Database", "was released with", "EMBL", "In partnership with EMBL-EBI."),
    ("Demis Hassabis", "won", "Nobel Prize in Chemistry", "Hassabis shared the 2024 prize."),
    ("John Jumper", "won", "Nobel Prize in Chemistry", "Jumper shared the 2024 prize."),
    ("David Baker", "won", "Nobel Prize in Chemistry", "Baker shared the 2024 prize."),
    ("DeepMind", "released", "AlphaFold3", "AlphaFold3 came out in 2024."),
    ("AlphaFold3", "predicts interactions with", "DNA", "It models protein-DNA interactions."),
    ("machine learning", "advances", "bioinformatics", "ML drives modern genomics."),
    ("neural network", "discovered", "Kepler-90i", "A neural network found this exoplanet."),
    ("Kepler space telescope", "found", "exoplanet", "Kepler discovered many exoplanets."),
    ("NASA", "operates", "Kepler space telescope", "Kepler is a NASA telescope."),
    ("Kepler-90i", "is an", "exoplanet", "Kepler-90i orbits a distant star."),
    ("machine learning", "powers", "AutoNav", "ML underlies rover autonomy."),
    # Connective bridges that unify the AI sub-fields and tie them to the
    # space and biotech applications (these create the cross-domain paths).
    ("deep learning", "is a form of", "machine learning", "Deep learning is a kind of machine learning."),
    ("machine learning", "is a branch of", "artificial intelligence", "ML is a branch of AI."),
    ("computer vision", "is powered by", "deep learning", "Modern computer vision uses deep learning."),
    ("large language models", "use", "deep learning", "LLMs are deep-learning systems."),
    ("AlphaFold", "uses", "machine learning", "AlphaFold is a machine-learning system."),
]


def _passage(prompt: str) -> str:
    parts = prompt.split('"""')
    return parts[1].lower() if len(parts) >= 3 else prompt.lower()


class StubLLM:
    """Offline stand-in. Returns canned triples for extraction prompts and a
    short deterministic answer for answer prompts. ``is_generative`` is True so
    it drives both code paths in tests."""

    name = "stub-llm"
    is_generative = True

    def complete(self, prompt: str, system=None) -> str:
        if "# Question" in prompt:
            return self._answer(prompt)
        return self._extract(prompt)

    def _extract(self, prompt: str) -> str:
        text = _passage(prompt)
        ents = [{"name": n, "type": t, "description": d}
                for (n, t, d) in ENTITIES if n.lower() in text]
        rels = [{"source": s, "relation": r, "target": o, "description": d}
                for (s, r, o, d) in RELATIONS
                if s.lower() in text and o.lower() in text]
        return json.dumps({"entities": ents, "relationships": rels})

    def _answer(self, prompt: str) -> str:
        cite = "[S1]" if "[S1]" in prompt else ""
        return ("Based on the retrieved sub-graph, the connected entities answer "
                f"the question. {cite}\nReasoning path: (stub deterministic answer).")
