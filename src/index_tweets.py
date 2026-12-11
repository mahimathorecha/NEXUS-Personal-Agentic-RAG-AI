from pathlib import Path

import chromadb
import ollama
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "clean_tweets.csv"
DB_DIR = PROJECT_ROOT / "chroma_db"

EMBEDDING_MODEL = "nomic-embed-text"
COLLECTION_NAME = "emotion_tweets"
BATCH_SIZE = 64

df = pd.read_csv(DATA_FILE).reset_index(drop=True)
total_rows = len(df)

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={
        "hnsw:space": "cosine",
        "hnsw:sync_threshold": 100_000,
    },
)

start_index = collection.count()

if start_index >= total_rows:
    print(f"Index already contains {start_index:,} tweets.")
else:
    print(f"Resuming at {start_index:,} of {total_rows:,} tweets.")

    for start in range(start_index, total_rows, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total_rows)
        batch = df.iloc[start:end]

        texts = batch["content"].astype(str).tolist()
        embedding_inputs = [f"search_document: {text}" for text in texts]

        response = ollama.embed(
            model=EMBEDDING_MODEL,
            input=embedding_inputs,
        )

        ids = [f"tweet-{i}" for i in range(start, end)]
        metadatas = [
            {
                "tweet_id": str(row.tweet_id),
                "sentiment": str(row.sentiment),
            }
            for row in batch.itertuples(index=False)
        ]

        collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=response.embeddings,
        )

        if end % (BATCH_SIZE * 10) == 0 or end == total_rows:
            print(f"Indexed {end:,}/{total_rows:,}")

    print(f"\nIndex complete. ChromaDB contains {collection.count():,} tweets.")