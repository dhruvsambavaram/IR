from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk


es = Elasticsearch(
    "http://localhost:9200",
    basic_auth=("elastic", "Elastic@123")
)


def create_index(self, index_name: str):
    return self.es.indices.create(index=index_name)

def list_indices(self):
    return [
        idx["index"]
        for idx in self.es.cat.indices(format="json")
    ]

def index_exists(self, index_name: str) -> bool:
    return bool(
        self.es.indices.exists(index=index_name)
    )

def delete_index(self, index_name: str):
    return self.es.indices.delete(index=index_name)



def insert_document(
    self,
    index_name: str,
    document: dict,
    doc_id=None
):
    return self.es.index(
        index=index_name,
        id=doc_id,
        document=document
    )

def get_document(
    self,
    index_name: str,
    doc_id: str
):
    return self.es.get(
        index=index_name,
        id=doc_id
    )

def update_document(
    self,
    index_name: str,
    doc_id: str,
    fields_to_update: dict
):
    return self.es.update(
        index=index_name,
        id=doc_id,
        doc={"doc": fields_to_update}
    )

def delete_document(
    self,
    index_name: str,
    doc_id: str
):
    return self.es.delete(
        index=index_name,
        id=doc_id
    )



def search_documents(
    self,
    index_name: str,
    query: dict,
    size: int = 10
):
    return self.es.search(
        index=index_name,
        query=query,
        size=size
    )

def count_documents(
    self,
    index_name: str,
    query: dict = None
):
    if query is None:
        query = {"match_all": {}}

    return self.es.count(
        index=index_name,
        query=query
    )



def bulk_insert(
    self,
    index_name: str,
    documents: list
):
    actions = [
        {
            "_index": index_name,
            "_source": doc
        }
        for doc in documents
    ]

    return bulk(self.es, actions)

if __name__ == "__main__":
    print("hi")

mapping = es.indices.get_mapping(
    index="news_headlines_v3"
)

properties = mapping["news_headlines_v3"]["mappings"]["properties"]

properties["headline_embedding"] = {
    "type": "dense_vector",
    "dims": 768,
    "index": True,
    "similarity": "cosine"
}

es.indices.create(
    index="news_headlines_bge",
    mappings={
        "properties": properties
    }
)
