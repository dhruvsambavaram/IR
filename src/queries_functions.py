from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
import pandas as pd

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

def query(query_sentence: str, k: int = 5):
    results = {}

    minilm_vector = minilm.encode(query_sentence).tolist()
    
    res_minilm = es.search(
        index="news_headlines_minilm",
        size=k,
        query={
            "knn": {
                "field": "embedding", 
                "query_vector": minilm_vector,
                "k": k
            }
        }
    )
    results["minilm"] = res_minilm["hits"]["hits"]

    e5_prompt = f"query: {query_sentence}"
    e5_vector = e5.encode(e5_prompt).tolist()
    
    res_e5 = es.search(
        index="news_headlines_e5",
        size=k,
        query={
            "knn": {
                "field": "embedding",
                "query_vector": e5_vector,
                "k": k
            }
        }
    )
    results["e5"] = res_e5["hits"]["hits"]

    bge_prompt = f"Represent this sentence for searching relevant passages: {query_sentence}"
    bge_vector = bge.encode(bge_prompt).tolist()
    
    res_bge = es.search(
        index="news_headlines_bge",
        size=k,
        query={
            "knn": {
                "field": "embedding",
                "query_vector": bge_vector,
                "k": k
            }
        }
    )
    results["bge"] = res_bge["hits"]["hits"]

    return results

def querys(query_sentence: str, k: int = 5):

    minilm_vector = minilm.encode(query_sentence).tolist()
    
    res_minilm = es.search(
        index="news_headlines_minilm",
        size=k,
        query={
            "knn": {
                "field": "embedding", 
                "query_vector": minilm_vector,
                "k": k
            }
        }
    )
    print(type(res_minilm))
    print(res_minilm.keys())
    print(res_minilm["hits"].keys())

def lexical_query(query_sentence: str, k: int = 5):

    response = es.search(
        index="news_headlines",
        size=k,
        query={
            "match": {
                "headline": query_sentence
            }
        }
    )

    return response["hits"]["hits"]

def score(rank: int) :
    return 1/(60 + rank)

def rrf(ranks: dict) :
    rrf_scores = {}
    doc_store = {} 

    for strategy, hits in ranks.items():
        for index, hit in enumerate(hits):
            doc_id = hit["_id"]
            rank = index + 1
            
            current_score = score(rank)
            
            if doc_id in rrf_scores:
                rrf_scores[doc_id] += current_score
            else:
                rrf_scores[doc_id] = current_score
                doc_store[doc_id] = hit

    sorted_docs = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    
    final_results = []
    for doc_id, combined_score in sorted_docs:
        final_hit = doc_store[doc_id].copy()
        final_hit["_rrf_score"] = combined_score 
        final_results.append(final_hit)
        
    return final_results

def get_all_system_results(query_sentence: str, k: int = 3):

    vector_results = query(query_sentence, k)

    lexical_results = lexical_query(query_sentence, k)

    return {
        "bm25": lexical_results,
        "minilm": vector_results["minilm"],
        "e5": vector_results["e5"],
        "bge": vector_results["bge"]
    }

def read():
    df = pd.read_table()

def lexical_query(query_sentence: str, k: int = 5):

    response = es.search(
        index="news_headlines",
        size=k,
        query={
            "match": {
                "headline": query_sentence
            }
        }
    )

    print(response)  # entire response

    return response["hits"]["hits"]


if __name__ == "__main__":
    response = es.search(
        index="news_headlines",
        size=5,
        query={
            "match": {
                "headline": "What are the latest updates on global inflation?"
            }
        }
    )

    print(response)