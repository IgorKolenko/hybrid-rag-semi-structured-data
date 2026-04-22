import pandas as pd
import numpy as np
from graph_const_from_dataset import create_neo4j_graph
from qdrant_store_data import store_articles_one_by_one_in_qdrant


if __name__ == "__main__":
    # Load the dataset
    df = pd.read_parquet('financial-news-data/financial_data.parquet.gzip')
    df_small = df.head(2000)

    # Define a list of sample publishers
    publishers = [
        'Reuters', 
        'Bloomberg', 
        'CNBC', 
        'Financial Times', 
        'The Economist', 
        'Wall Street Journal',
        'Forbes',
        'Business Insider',
        'MarketWatch',
        "Barron's",
        'The New York Times',
        'The Washington Post',
        'Investing.com',
        'Seeking Alpha',
        'The Motley Fool'
    ]

    # Get the number of rows in the dataset
    num_rows = len(df_small)

    # Add a new column 'Publisher' with a random choice from the list for each row
    df_small['Publisher'] = np.random.choice(publishers, size=num_rows)

    # Add columns for likes, dislikes, and shares
    # Using random numbers that look realistic for article statistics
    df_small['Likes'] = np.random.randint(1000, 10000, size=num_rows)
    df_small['Dislikes'] = np.random.randint(100, 5000, size=num_rows)
    df_small['Shares'] = np.random.randint(1000, 10000, size=num_rows)

    uri = "neo4j+s://59e1fbcc.databases.neo4j.io" 
    user = "user"  
    password = "password"

    create_neo4j_graph(
        uri=uri,
        user=user,
        password=password,
        df=df_small
    )

    store_articles_one_by_one_in_qdrant(df_small)
