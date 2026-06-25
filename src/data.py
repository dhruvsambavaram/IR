import csv
from elasticsearch import Elasticsearch
from elasticsearch.helpers import scan
from tqdm import tqdm

# 1. Connect to your local Elasticsearch
es = Elasticsearch(
    "http://localhost:9200",
    basic_auth=("elastic", "Elastic@123")
)
INDEX_NAME = "news_headlines"  # Make sure this matches your index name
output_csv_path = "news_synthetic_questions.csv"

print("Starting free synthetic question generation pipeline...")

with open(output_csv_path, mode="w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    # Write the exact columns you need
    writer.writerow(["question", "gold_doc_id"])

    # Stream documents from Elasticsearch using scan
    docs_cursor = scan(
        es,
        index=INDEX_NAME,
        query={"query": {"match_all": {}}},
        _source=["headline"],
    )

    for doc in tqdm(docs_cursor, desc="Processing Articles"):
        doc_id = doc["_id"]
        headline = doc["_source"].get("headline", "")

        if headline:
            # Turn the headline into a user-like search intent question
            pseudo_question = f"What details are available about: {headline}?"
            
            # Write directly to the CSV
            writer.writerow([pseudo_question, doc_id])

print(f"\nSuccess! Your file has been saved to: {output_csv_path}")