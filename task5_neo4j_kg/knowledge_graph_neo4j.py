
import os
import getpass
import spacy
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()
NEO4J_URI = "neo4j://127.0.0.1:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD") or getpass.getpass("Enter your Neo4j password: ")

corpus = [
    "John Smith works for TechCorp Solutions.",
    "TechCorp Solutions is a subsidiary of Global Innovations Inc.",
    "Maria Garcia works for DataStream Analytics.",
    "DataStream Analytics is a subsidiary of Global Innovations Inc.",
    "Robert Chen works for Global Innovations Inc.",
    "Priya Nair works for CloudNet Systems.",
    "CloudNet Systems is a subsidiary of Global Innovations Inc.",
    "David Lee works for TechCorp Solutions.",
    "Global Innovations Inc. is a subsidiary of Meridian Holdings.",
    "Sarah Johnson works for Meridian Holdings."
]
print("Loading NLP model...")
nlp = spacy.load("en_core_web_sm")

def extract_triple(sentence, doc):
    # Map tokens to their containing entity text for precise extraction of multi-token entities
    entity_map = {}
    for ent in doc.ents:
        for token in ent:
            entity_map[token] = ent.text

    # Locate root verb in the dependency tree
    root = None
    for token in doc:
        if token.dep_ == "ROOT":
            root = token
            break
            
    if root is None:
        return None

    subj = None
    relation = None
    obj = None

    # Find the nominal subject (nsubj) of the verb
    for child in root.children:
        if child.dep_ == "nsubj":
            subj = entity_map.get(child, child.text)

    # Resolve relationship using grammatical dependency paths
    if root.lemma_ == "work":
        # Identify the preposition 'for' and its prepositional object (pobj)
        for child in root.children:
            if child.dep_ == "prep" and child.text.lower() == "for":
                for grandchild in child.children:
                    if grandchild.dep_ == "pobj":
                        obj = entity_map.get(grandchild, grandchild.text)
                        relation = "WORKS_FOR"
    elif root.lemma_ == "be":
        # Identify attribute 'subsidiary' and preposition 'of' and its prepositional object (pobj)
        for child in root.children:
            if child.dep_ == "attr" and child.text.lower() == "subsidiary":
                for grandchild in child.children:
                    if grandchild.dep_ == "prep" and grandchild.text.lower() == "of":
                        for ggchild in grandchild.children:
                            if ggchild.dep_ == "pobj":
                                obj = entity_map.get(ggchild, ggchild.text)
                                relation = "SUBSIDIARY_OF"
    
    if subj and relation and obj:
        return (subj, relation, obj)
    return None

print("\nExtracting entities and relationships from text...")
triples = []
for sentence in corpus:
    doc = nlp(sentence)
    triple = extract_triple(sentence, doc)
    if triple:
        triples.append(triple)
        print(f"  {sentence}")
        print(f"    -> ({triple[0]}) -[{triple[1]}]-> ({triple[2]})")
 
print(f"\nExtracted {len(triples)} relationships from {len(corpus)} sentences.")
 
def load_into_neo4j(driver, triples):
    # Batch data splits for UNWIND queries
    works_for_data = []
    subsidiary_of_data = []
    
    for subject, relation, obj in triples:
        if relation == "WORKS_FOR":
            works_for_data.append({"subject": subject, "object": obj})
        elif relation == "SUBSIDIARY_OF":
            subsidiary_of_data.append({"subject": subject, "object": obj})
            
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")  # clear old data first
        
        # Batch load WORKS_FOR relations
        if works_for_data:
            session.run(
                """
                UNWIND $batch AS row
                MERGE (p:Person {name: row.subject})
                MERGE (c:Company {name: row.object})
                MERGE (p)-[:WORKS_FOR]->(c)
                """,
                batch=works_for_data
            )
            
        # Batch load SUBSIDIARY_OF relations
        if subsidiary_of_data:
            session.run(
                """
                UNWIND $batch AS row
                MERGE (sub:Company {name: row.subject})
                MERGE (parent:Company {name: row.object})
                MERGE (sub)-[:SUBSIDIARY_OF]->(parent)
                """,
                batch=subsidiary_of_data
            )
    print("Knowledge graph loaded into Neo4j using batched UNWIND.")

MULTI_HOP_QUERY = """
MATCH (employee:Person)-[:WORKS_FOR]->(subsidiary:Company)-[:SUBSIDIARY_OF]->(parent:Company)
RETURN employee.name AS employee, subsidiary.name AS subsidiary, parent.name AS parent_company
ORDER BY parent_company, subsidiary
"""

def run_multi_hop_query(driver):
    with driver.session() as session:
        result = session.run(MULTI_HOP_QUERY)
        rows = [record.data() for record in result]
    return rows

if __name__ == "__main__":
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
 
    try:
        driver.verify_connectivity()
        print(f"\nConnected to Neo4j at {NEO4J_URI}")
 
        load_into_neo4j(driver, triples)
 
        print("\n--- Multi-hop query: employees who work for a subsidiary of a parent company ---")
        rows = run_multi_hop_query(driver)
        for row in rows:
            print(f"  {row['employee']} works for {row['subsidiary']}, "
                  f"a subsidiary of {row['parent_company']}")
 
        print(f"\nFound {len(rows)} employees matching the pattern.")
 
    finally:
        driver.close()