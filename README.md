# HSBC Graph AI

A collection of 5 projects covering core Graph Neural Network and graph database concepts — node classification, link prediction, graph embeddings, fraud detection, and knowledge graph construction — implemented using **PyTorch Geometric** and **Neo4j**.

---

## Results Summary

| # | Task | Model | Dataset | Key Result |
| :-: | :--- | :-: | :--- | :--- |
| **1** | Node Classification | GCN | Cora (citation network) | **80.7% test accuracy** (homophily: 0.81) |
| **2** | Link Prediction | GraphSAGE | Facebook Page-Page network | **95.8% AUC** (transductive)<br>**97.1% AUC** (inductive, unseen nodes) |
| **3** | Graph Embeddings | Node2Vec | MovieLens-1M | Cosine-similarity recommendations;<br>two walk strategies compared (2-hop bipartite walks) — 1/5 movie overlap between strategies |
| **4** | Fraud Detection | Heterogeneous GAT | Elliptic++ (real Bitcoin blockchain) | **96.9% AUC**, **89.0% recall**<br>on real illicit wallets |
| **5** | Knowledge Graph | Neo4j + spaCy NLP | Custom text corpus | Dependency-parsed extraction +<br>batched UNWIND loading;<br>multi-hop query identifies 5/5 target employees |

*(All figures above are taken directly from the actual terminal output of each script — see the per-task sections below.)*

---

## Project Structure

```
HSBC_Graph_AI/
├── data/                 (global datasets cache)
│   ├── Cora/
│   ├── Facebook/
│   └── MovieLens/
├── requirements.txt      (project-wide dependencies)
├── README.md
├── task1_gcn/
│   ├── data/             (download destination for Cora if not cached)
│   └── gcn_node_classification.py
├── task2_graphsage/
│   ├── data/             (download destination for Facebook if not cached)
│   └── graphsage_link_prediction.py
├── task3_node2vec/
│   ├── data/             (download destination for MovieLens if not cached)
│   └── node2vec_recommendation.py
├── task4_gat_fraud/
│   ├── data/             (elliptic transaction files should be placed here)
│   └── gat_fraud_detection.py
└── task5_neo4j_kg/
    ├── .env              (not committed - holds your Neo4j password)
    └── knowledge_graph_neo4j.py
```

---

## Environment & Installation

- **OS:** Windows (PowerShell) / WSL (Ubuntu) — all scripts tested on both
- **Python:** 3.12
- **Core frameworks:** PyTorch, PyTorch Geometric, Neo4j Python Driver, spaCy

To install all dependencies for the entire project:
```powershell
pip install -r requirements.txt
```

Some scripts set `KMP_DUPLICATE_LIB_OK=TRUE` internally to avoid a known Windows-only OpenMP/PyTorch DLL conflict — no manual action needed.

---

## Task 1: Node Classification with GCN

**Goal:** Classify academic papers into one of 7 research topics using both their content (word features) and citation links.

**Dataset:** [Cora](https://relational.fit.cvut.cz/dataset/CORA) — 2,708 papers, 10,556 citation edges, 1,433-dim bag-of-words features, 7 classes.

**Approach:**
- The graph's **homophily ratio is calculated first** (`torch_geometric.utils.homophily`) to verify that neighborhood aggregation is a principled choice for this dataset. Cora's measured homophily of **0.81** confirms strong neighborhood clustering.
- 2-layer GCN (`GCNConv`) with **64 hidden channels** — each layer performs message passing, updating a node's representation using its own features plus its neighbors'.
- Trained for 100 epochs with cross-entropy loss on the standard 140-node labeled training split.

**Result:** **Final Test Accuracy: 0.8070 (80.7%)**

**Run:**
```powershell
cd task1_gcn
python gcn_node_classification.py
```

---

## Task 2: Link Prediction with GraphSAGE

**Goal:** Predict missing/future connections in a social network, and specifically test whether the model generalizes to users it has never seen during training (inductive learning).

**Dataset:** Facebook Page-Page network — 22,470 nodes, 171,002 edges, 128-dim features (via SVD on raw indicator features).

**Approach:**
- **Data leakage prevention:** The node split into seen/unseen sets is performed *before* feature generation. `TruncatedSVD` is fit strictly on the training (seen) nodes, and the seen-only subgraph is re-indexed to a compact `[0..N_seen-1]` space, ensuring that no target features from unseen nodes contaminate the training space.
- Edge-level train/val/test split (`RandomLinkSplit`) with negative sampling.
- 2-layer GraphSAGE (`SAGEConv`) encoder + dot-product decoder for edge scoring.
- **Inductive test:** 5% of nodes (1,123) were fully removed from training — no features or edges seen at all — then embedded for the first time after training finished, using only their real neighbors.

**Result:**
- Standard (transductive) test AUC: **0.9578**
- Inductive (unseen-node) test AUC: **0.9709** — confirms the model generalizes to brand-new nodes, not just the ones it trained on. Results are leakage-free.

**Run:**
```powershell
cd task2_graphsage
python graphsage_link_prediction.py
```

---

## Task 3: Graph Embeddings with Node2Vec

**Goal:** Learn embeddings for a bipartite user-item graph and use cosine similarity to recommend items.

**Dataset:** MovieLens-1M — 6,038 users, 3,533 movies, 575,281 "liked" interactions (rating ≥ 4).

**Approach:**
- Custom 2nd-order biased random walk (Node2Vec's `p`/`q` parameters), implemented in plain Python to avoid a fragile `torch_cluster` C++ build dependency.
- **Bipartite-aware walks:** A **2-hop neighborhood map** is precomputed so that the walk's structural similarity check operates across alternating user-item layers correctly. Standard 1-hop intersection always fails on a bipartite graph (users and items never share direct neighbors), so the 2-hop map identifies same-type nodes that share an intermediary, ensuring the `p`/`q` parameters produce genuinely guided walks rather than random oscillations.
- Word2Vec (skip-gram, via `gensim`) trained on the walks to produce 64-dim node embeddings.
- Cosine similarity between a user's embedding and all movie embeddings, filtered to reasonably popular movies, ranks recommendations.
- **Two walk strategies compared:** a "local" (BFS-like) and an "exploratory" (DFS-like) configuration, to demonstrate that the walk strategy genuinely changes what the embeddings capture.

**Result:** The two strategies' top-5 recommendation lists for the same user showed **1 movie in common**, confirming the strategy choice has a real, measurable effect on the embeddings — not just added noise.

**Run:**
```powershell
cd task3_node2vec
python node2vec_recommendation.py
```

---

## Task 4: Fraud Detection with a Heterogeneous GAT

**Goal:** Model financial transactions as a graph and classify accounts as fraudulent using a Graph Attention Network, handling severe class imbalance and a genuinely heterogeneous graph structure.

**Dataset:** [Elliptic++](https://github.com/git-disl/EllipticPlusPlus) — real Bitcoin blockchain data: 203,769 transactions + 822,942 wallet addresses, connected by real money-flow edges. ~5.4% of labeled wallets are illicit.

**Approach:**
- Heterogeneous graph (`HeteroData`) with two real node types — `Wallet` and `Transaction` — and real bipartite edges between them.
- 2-layer heterogeneous GAT (`GATConv` + `HeteroConv`), with attention weights extracted and inspected for individual wallets.
- **Directional flow preservation:** The incoming (`rev_sends`) and outgoing (`sends_to`) flow embeddings are **concatenated** (`torch.cat([out_a, out_b], dim=-1)`) rather than summed. In AML, incoming mules and outgoing extractors have opposite behavioral signatures — summing them causes toxic semantic blending that lets fraud cancel itself out. Concatenation preserves both signals for the classifier.
- Class imbalance handled via a weighted loss (`pos_weight=17.6`) and evaluation via precision/recall/F1/AUC instead of plain accuracy, explicitly compared against a naive "always predict legit" baseline (**94.6% accuracy, 0% recall** — it misses every real fraud case).

**Result (final test set):**
- AUC: **0.9692**
- Precision: **0.3552**
- Recall: **0.8903** (fraction of real fraud wallets caught)
- F1: **0.5078**

Recall is prioritized over precision by design — in AML, missing real fraud is far costlier than a false alarm.

**Run:**
```powershell
cd task4_gat_fraud
python gat_fraud_detection.py
```
*(Requires the Elliptic++ dataset files placed in `data/` — see script header for exact file names and placement.)*

---

## Task 5: Knowledge Graph Construction and Querying

**Goal:** Build a small knowledge graph from raw text using an NLP pipeline, store it in Neo4j, and extract multi-hop relationships via Cypher — specifically, finding employees who work for a subsidiary of a parent company.

**Approach:**
- **Entity extraction:** spaCy's `en_core_web_sm` NER model identifies `Person` and `Company` entities in each sentence of a small text corpus.
- **Relationship extraction:** Uses **spaCy dependency parsing** (`token.dep_`) to trace grammatical subject-object relationships from the dependency tree rather than fragile substring matching. The root verb's lemma (`work` → `WORKS_FOR`, `be` + `subsidiary` → `SUBSIDIARY_OF`) determines the relation type, and subjects/objects are resolved by walking `nsubj`, `prep`/`pobj`, and `attr` dependency arcs.
- **Graph database:** The extracted (subject, relation, object) triples are **batched by relation type** and loaded into Neo4j via **`UNWIND` Cypher statements** — one network round-trip per relation type instead of one per triple, eliminating the latency wall from unbatched writes.
- **Multi-hop query:**
  ```cypher
  MATCH (employee:Person)-[:WORKS_FOR]->(subsidiary:Company)-[:SUBSIDIARY_OF]->(parent:Company)
  RETURN employee.name, subsidiary.name, parent.name
  ```

**Result:** 10/10 relationships correctly extracted from the corpus. The multi-hop query correctly identified **all 5 employees** working for a subsidiary of a parent company (across a 3-level company hierarchy), while correctly excluding the employee who works directly for the top-level parent.

**Setup:**
1. Start a Neo4j instance (Neo4j Desktop or AuraDB), note its connection URI and password.
2. Create a `.env` file in `task5_neo4j_kg/` with:
   ```
   NEO4J_PASSWORD=your_password_here
   ```
3. Run:
```powershell
python -m spacy download en_core_web_sm
cd task5_neo4j_kg
python knowledge_graph_neo4j.py
```

---

## Notes

- Datasets for Tasks 2 and 4 were sourced from GitHub-hosted mirrors instead of their original hosts (`graphmining.ai`, Kaggle/Git-LFS), which were blocked on the development network — same underlying data either way.
- All results in this README are taken verbatim from actual script runs (terminal logs available on request), not estimated or reproduced from external benchmarks.
