from sentence_transformers import SentenceTransformer
from elasticsearch import Elasticsearch
from sklearn.metrics import pairwise_distances

minilm = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

e5 = SentenceTransformer(
    "intfloat/e5-base-v2"
)

bge = SentenceTransformer(
    "BAAI/bge-base-en-v1.5"
)

es = Elasticsearch(
    "http://localhost:9200",
    basic_auth=("elastic", "Elastic@123")
)

from elasticsearch.helpers import scan, bulk

def populate_e5():

    docs = scan(
        es,
        index="news_headlines_v2"
    )

    actions = []

    for doc in docs:

        src = doc["_source"]

        text = "passage: " + src["headline"]

        emb = e5.encode(
            text,
            normalize_embeddings=True
        )

        actions.append({
            "_index": "news_headlines_e5",
            "_source": {
                **src,
                "embedding": emb.tolist()
            }
        })

        if len(actions) >= 500:
            bulk(es, actions)
            actions.clear()

    if actions:
        bulk(es, actions)

    print("E5 indexing complete")

if __name__ == "__main__":
    populate_e5()
