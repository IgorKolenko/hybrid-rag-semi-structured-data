#!/usr/bin/env python3
"""
Build a knowledge graph in Neo4j from a CSV file.
The CSV has the format (pipe-separated columns):
node_1|node_1_label|node_2|node_2_label|edge|chunk_id

Requires:
- pandas
- networkx
- seaborn
- neo4j

Usage:
  python build_kg_from_csv.py

Adjust `filename`, `uri`, `user`, and `password` as needed.
"""

import os
import random
from pathlib import Path

import pandas as pd
import networkx as nx
import seaborn as sns
from neo4j import GraphDatabase


#######################
# Configuration
#######################
# Name of the CSV file in `data_output` directory
filename = "university_of_notre_dame-graph.csv"

# Neo4j connection details
uri = "neo4j+s://59e1fbcc.databases.neo4j.io"
user = "neo4j"
password = "dJh9qh5q5RNpeHh6zJyu7K9vfbBccgwG3Az5s9iSI_c"

# Color palette for assigning random colors to communities
palette = "hls"


#######################
# Helper Functions
#######################
def colors2Community(communities) -> pd.DataFrame:
    """
    Assign a random color from the chosen palette to each community.
    """
    p = sns.color_palette(palette, len(communities)).as_hex()
    random.shuffle(p)
    rows = []
    group = 0
    for community in communities:
        color = p.pop()
        group += 1
        for node in community:
            rows.append({"node": node, "color": color, "group": group})
    df_colors = pd.DataFrame(rows)
    return df_colors


def create_node(tx, node_id, node_name, node_label, group, color, size):
    """
    Dynamically MERGE a node with label from 'node_label'.
    - 'id' is used to uniquely identify the node.
    - 'name' is also stored so you can see the original text (node_1 / node_2).
    - If 'node_label' is empty or None, we default to 'Miscellaneous'.
    """
    if not node_label:
        node_label = "Miscellaneous"
    # Safely handle backticks
    label_escaped = node_label.replace("`", "``")

    query = f"""
    MERGE (n:`{label_escaped}` {{id: $node_id}})
    ON CREATE SET
        n.name = $node_name,
        n.group = $group,
        n.color = $color,
        n.size = $size
    ON MATCH SET
        n.name = $node_name,
        n.group = $group,
        n.color = $color,
        n.size = $size
    """
    tx.run(query, node_id=node_id, node_name=node_name, group=group, color=color, size=size)


def create_edge(tx, node1_id, node2_id, relationship, weight):
    """
    Dynamically MERGE a relationship label from 'relationship'.
    For example, if relationship == 'contextual proximity',
    the relationship in Neo4j becomes :contextual_proximity.
    """
    # Convert spaces -> underscores, remove backticks
    rel_label = relationship.replace(" ", "_").replace("`", "").strip()
    if not rel_label:
        # fallback if edge is somehow empty
        rel_label = "REL"

    query = f"""
    MATCH (n1 {{id: $node1_id}}), (n2 {{id: $node2_id}})
    MERGE (n1)-[r:`{rel_label}` {{title: $relationship}}]->(n2)
    ON CREATE SET r.weight = $weight
    ON MATCH SET r.weight = $weight
    """
    tx.run(query, node1_id=node1_id, node2_id=node2_id,
           relationship=relationship, weight=weight)


#######################
# Main Execution
#######################
def build_knowledge_graph_from_csv():
    # 1. Read the CSV
    data_dir = Path("./data_output")
    csv_path = data_dir / filename
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find CSV: {csv_path}")

    dfg = pd.read_csv(csv_path, sep="|")

    # 2. Clean up and prepare data
    dfg.replace("", pd.NA, inplace=True)
    dfg.dropna(subset=["node_1", "node_2", "edge"], inplace=True)

    # If you want to scale the weight or do something else, you can do so here
    # For consistency with the previous script, we define a fixed count=4
    dfg["count"] = 4

    # 3. Build a NetworkX graph
    G = nx.Graph()
    for index, row in dfg.iterrows():
        node1 = str(row["node_1"])
        node2 = str(row["node_2"])
        label1 = row.get("node_1_label", "Miscellaneous")
        label2 = row.get("node_2_label", "Miscellaneous")
        edge_type = row["edge"]

        # Add nodes (with labels)
        if not G.has_node(node1):
            G.add_node(node1, label=label1)
        if not G.has_node(node2):
            G.add_node(node2, label=label2)

        # Add edge
        G.add_edge(
            node1, 
            node2, 
            title=edge_type, 
            weight=1.0  # or row["count"] / 4, etc.
        )

    # 4. Optionally identify communities and assign colors
    communities_generator = nx.community.girvan_newman(G)
    top_level_communities = next(communities_generator)
    next_level_communities = next(communities_generator)
    communities = sorted(map(sorted, next_level_communities))

    colors_df = colors2Community(communities)
    for _, c_row in colors_df.iterrows():
        node_id = c_row["node"]
        G.nodes[node_id]["group"] = c_row["group"]
        G.nodes[node_id]["color"] = c_row["color"]
        G.nodes[node_id]["size"] = G.degree[node_id]  # or any metric

    # 5. Connect to Neo4j
    driver = GraphDatabase.driver(uri, auth=(user, password))

    # OPTIONAL: Clean out existing nodes/relationships
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")

    # 6. Write nodes/edges to Neo4j
    with driver.session() as session:
        # Write each node
        for node_id, props in G.nodes(data=True):
            node_label = props.get("label", "Miscellaneous")
            group = props.get("group", 0)
            color = props.get("color", "#FFFFFF")
            size = props.get("size", 1)

            session.write_transaction(
                create_node,
                node_id=node_id,
                node_name=node_id,
                node_label=node_label,
                group=group,
                color=color,
                size=size,
            )

        # Write each edge
        for u, v, data in G.edges(data=True):
            relationship = data.get("title", "")
            weight = data.get("weight", 1.0)
            session.write_transaction(
                create_edge,
                node1_id=u,
                node2_id=v,
                relationship=relationship,
                weight=weight,
            )

    driver.close()
    print(f"Knowledge graph created from CSV: {csv_path}")


if __name__ == "__main__":
    build_knowledge_graph_from_csv()
