import pandas as pd
import numpy as np
from pathlib import Path
import random
import os
import sys
from helpers.df_helpers import texts2Dataframe
from helpers.df_helpers import df2Graph
from helpers.df_helpers import graph2Df
import networkx as nx
import seaborn as sns
from neo4j import GraphDatabase
import json
from multiprocessing import Pool

palette = "hls"


def contextual_proximity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construct contextual proximity edges based on chunk co-occurrence.
    """
    # Melt the dataframe into a list of nodes
    dfg_long = pd.melt(
        df, id_vars=["chunk_id"], value_vars=["node_1", "node_2"], value_name="node"
    )
    dfg_long.drop(columns=["variable"], inplace=True)

    # Self-join with chunk_id as the key -> link terms in the same text chunk
    dfg_wide = pd.merge(dfg_long, dfg_long, on="chunk_id", suffixes=("_1", "_2"))

    # Drop self loops
    self_loops_drop = dfg_wide[dfg_wide["node_1"] == dfg_wide["node_2"]].index
    dfg2 = dfg_wide.drop(index=self_loops_drop).reset_index(drop=True)

    # Group and count edges
    dfg2 = (
        dfg2.groupby(["node_1", "node_2"])
        .agg({"chunk_id": [",".join, "count"]})
        .reset_index()
    )
    dfg2.columns = ["node_1", "node_2", "chunk_id", "count"]
    dfg2.replace("", np.nan, inplace=True)
    dfg2.dropna(subset=["node_1", "node_2"], inplace=True)

    # Drop edges with count == 1
    dfg2 = dfg2[dfg2["count"] != 1]
    dfg2["edge"] = "contextual proximity"
    return dfg2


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


##
# Neo4j HELPER FUNCTIONS
##
def create_node(tx, node_id, node_name, node_label, group, color, size):
    """
    Dynamically MERGE a node with label from 'node_label'.
    - 'id' is used to uniquely identify the node.
    - 'name' is also stored so you can directly see the original text (node_1 / node_2).
    - If 'node_label' is empty or None, use 'Miscellaneous' as fallback.
    """
    if not node_label:
        node_label = "Miscellaneous"

    # Replace backticks to avoid escaping issues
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
    For example, if relationship == "contextual proximity",
    the label becomes :contextual_proximity in Neo4j.
    """
    # Clean up the relationship string to make it a valid label
    # e.g. "contextual proximity" -> "contextual_proximity"
    # Also handle other special characters if necessary
    rel_label = relationship.replace(" ", "_").replace("`", "").strip()
    if not rel_label:
        # Fallback if, for some reason, the edge label is empty
        rel_label = "REL"

    # We also store the "title" property so we can see the original edge text
    query = f"""
    MATCH (n1 {{id: $node1_id}}), (n2 {{id: $node2_id}})
    MERGE (n1)-[r:`{rel_label}` {{title: $relationship}}]->(n2)
    ON CREATE SET r.weight = $weight
    ON MATCH SET r.weight = $weight
    """
    tx.run(
        query,
        node1_id=node1_id,
        node2_id=node2_id,
        relationship=relationship,
        weight=weight
    )


def process_theme(args):
    """
    For each theme (key) and paragraph list (value),
    create a knowledge graph in Neo4j using custom labels and node names.
    """
    theme, paragraph_list = args

    print("Creating knowledge graph for " + theme)
    df = texts2Dataframe(paragraph_list)

    theme_filename = theme.lower().replace(' ', '_')

    # Set to True to regenerate the graph with your LLM
    regenerate = True

    outputdirectory = Path("./data_output")
    if not os.path.exists(outputdirectory):
        os.makedirs(outputdirectory)

    if regenerate:
        concepts_list = df2Graph(df, model='llama3.1')
        dfg = graph2Df(concepts_list)

        # Save outputs for debugging/future reference
        dfg.to_csv(outputdirectory / f"{theme_filename}-graph.csv", sep="|", index=False)
        df.to_csv(outputdirectory / f"{theme_filename}-chunks.csv", sep="|", index=False)
    else:
        dfg = pd.read_csv(outputdirectory / f"{theme_filename}-graph.csv", sep="|")

    # Clean up empty strings and drop bad rows
    dfg.replace("", np.nan, inplace=True)
    dfg.dropna(subset=["node_1", "node_2", "edge"], inplace=True)

    # We'll set count=4 so the weight in Neo4j can be 4/4=1, or any desired scale
    dfg["count"] = 4

    ##
    # BUILD A NETWORKX GRAPH
    ##
    G = nx.Graph()

    # Add nodes & edges to the graph
    for index, row in dfg.iterrows():
        # Node text
        node1 = str(row["node_1"])
        node2 = str(row["node_2"])

        # Node labels (e.g. "Person", "Place", etc.), defaulting to "Miscellaneous"
        label1 = row.get("node_1_label", "Miscellaneous")
        label2 = row.get("node_2_label", "Miscellaneous")

        # Add nodes if they don't already exist
        if not G.has_node(node1):
            G.add_node(node1, label=label1)
        if not G.has_node(node2):
            G.add_node(node2, label=label2)

        # Add edge
        G.add_edge(
            node1,
            node2,
            title=row["edge"],
            weight=row["count"] / 4
        )

    ##
    # IDENTIFY COMMUNITIES (OPTIONAL)
    ##
    communities_generator = nx.community.girvan_newman(G)
    top_level_communities = next(communities_generator)
    next_level_communities = next(communities_generator)
    communities = sorted(map(sorted, next_level_communities))

    # Assign colors/groups to nodes
    colors = colors2Community(communities)
    for _, c_row in colors.iterrows():
        node_id = c_row["node"]
        G.nodes[node_id]["group"] = c_row["group"]
        G.nodes[node_id]["color"] = c_row["color"]
        # Use node degree for size, or define your own metric
        G.nodes[node_id]["size"] = G.degree[node_id]

    ##
    # CONNECT TO NEO4J AND LOAD THE GRAPH
    ##
    uri = "neo4j+s://59e1fbcc.databases.neo4j.io"  # Adjust to your Neo4j URI
    user = "neo4j"                                # Adjust to your Neo4j username
    password = "dJh9qh5q5RNpeHh6zJyu7K9vfbBccgwG3Az5s9iSI_c"  # Adjust to your Neo4j password

    driver = GraphDatabase.driver(uri, auth=(user, password))

    # OPTIONAL: Clean out existing nodes/relationships for this theme
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")

    # Write nodes and edges to Neo4j
    with driver.session() as session:
        # Write each node
        for node_id, props in G.nodes(data=True):
            node_label = props.get("label", "Miscellaneous")  # e.g. "Person", "Object"
            group = props.get("group", 0)
            color = props.get("color", "#FFFFFF")
            size = props.get("size", 1)
            # Pass node_id as the 'id' and also as 'name'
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
            # The "title" field from the DataFrame is used as the relationship name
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
    print(f"Finished creating knowledge graph for {theme}")


def create_kg(paragraph_dict):
    """
    Multiprocess each (theme -> list_of_paragraphs) to build graphs in parallel.
    """
    outputdirectory = Path("./data_output")
    if not os.path.exists(outputdirectory):
        os.makedirs(outputdirectory)

    # Prepare (theme, paragraphs) pairs for parallel processing
    args_list = [(theme, paragraph_dict[theme]) for theme in paragraph_dict]

    # Use multiprocessing to process themes
    with Pool() as pool:
        pool.map(process_theme, args_list)

    print("Knowledge graph creation complete")
