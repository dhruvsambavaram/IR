from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np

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


def eval_res(row):

    results = {}

    question = row["question"]

    # MiniLM
    minilm_vector = minilm.encode(question).tolist()

    res_minilm = es.search(
        index="news_headlines_minilm",
        size=5,
        query={
            "knn": {
                "field": "embedding",
                "query_vector": minilm_vector,
                "k": 5
            }
        }
    )

    results["minilm"] = [
        hit["_id"]
        for hit in res_minilm["hits"]["hits"]
    ]

    # E5
    e5_prompt = f"query: {question}"
    e5_vector = e5.encode(e5_prompt).tolist()

    res_e5 = es.search(
        index="news_headlines_e5",
        size=5,
        query={
            "knn": {
                "field": "embedding",
                "query_vector": e5_vector,
                "k": 5
            }
        }
    )

    results["e5"] = [
        hit["_id"]
        for hit in res_e5["hits"]["hits"]
    ]

    # BGE
    bge_prompt = (
        f"Represent this sentence for searching relevant passages: "
        f"{question}"
    )

    bge_vector = bge.encode(bge_prompt).tolist()

    res_bge = es.search(
        index="news_headlines_bge",
        size=5,
        query={
            "knn": {
                "field": "embedding",
                "query_vector": bge_vector,
                "k": 5
            }
        }
    )

    results["bge"] = [
        hit["_id"]
        for hit in res_bge["hits"]["hits"]
    ]

    # BM25
    response = es.search(
        index="news_headlines",
        size=5,
        query={
            "match": {
                "headline": question
            }
        }
    )

    results["bm25"] = [
        hit["_id"]
        for hit in response["hits"]["hits"]
    ]

    return results


def recall_at_1(row, ranks):
    gold = str(row["gold_doc_id"])

    if len(ranks) == 0:
        return 0

    return int(ranks[0] == gold)


def recall_at_5(row, ranks):
    gold = str(row["gold_doc_id"])

    return int(gold in ranks)


def mrr(row, ranks):
    gold = str(row["gold_doc_id"])

    try:
        rank = ranks.index(gold) + 1
        return 1.0 / rank
    except ValueError:
        return 0.0


def nDGC(row, ranks):
    gold = str(row["gold_doc_id"])

    try:
        rank = ranks.index(gold) + 1
        return 1.0 / np.log2(rank + 1)
    except ValueError:
        return 0.0


def metrics(results, row):

    return {
        "minilm": [
            recall_at_1(row, results["minilm"]),
            recall_at_5(row, results["minilm"]),
            mrr(row, results["minilm"]),
            nDGC(row, results["minilm"])
        ],

        "e5": [
            recall_at_1(row, results["e5"]),
            recall_at_5(row, results["e5"]),
            mrr(row, results["e5"]),
            nDGC(row, results["e5"])
        ],

        "bge": [
            recall_at_1(row, results["bge"]),
            recall_at_5(row, results["bge"]),
            mrr(row, results["bge"]),
            nDGC(row, results["bge"])
        ],

        "bm25": [
            recall_at_1(row, results["bm25"]),
            recall_at_5(row, results["bm25"]),
            mrr(row, results["bm25"]),
            nDGC(row, results["bm25"])
        ]
    }


def evaluate_row(row):

    results = eval_res(row)
    scores = metrics(results, row)

    return pd.Series({
        "minilm_recall@1": scores["minilm"][0],
        "minilm_recall@5": scores["minilm"][1],
        "minilm_mrr": scores["minilm"][2],
        "minilm_ndcg": scores["minilm"][3],

        "e5_recall@1": scores["e5"][0],
        "e5_recall@5": scores["e5"][1],
        "e5_mrr": scores["e5"][2],
        "e5_ndcg": scores["e5"][3],

        "bge_recall@1": scores["bge"][0],
        "bge_recall@5": scores["bge"][1],
        "bge_mrr": scores["bge"][2],
        "bge_ndcg": scores["bge"][3],

        "bm25_recall@1": scores["bm25"][0],
        "bm25_recall@5": scores["bm25"][1],
        "bm25_mrr": scores["bm25"][2],
        "bm25_ndcg": scores["bm25"][3],
    })


if __name__ == "__main__":

    df = pd.read_csv("news_synthetic_questions.csv")
    print("csv read")


    metric_df = df.apply(
        evaluate_row,
        axis=1
    )

    print("metrics ready")

    df = pd.concat(
        [df, metric_df],
        axis=1
    )

    print("done")

    df.to_csv(
        "news_synthetic_questions_evaluated.csv",
        index=False
    )

    print("saved to news_synthetic_questions_evaluated.csv")