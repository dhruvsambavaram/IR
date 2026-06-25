from queries_functions import get_all_system_results


def read_queries(filename):

    with open(filename, "r", encoding="utf-8") as f:
        return [
            line.strip()
            for line in f
            if line.strip()
        ]


def extract_doc_ids(hits):

    return [hit["_id"] for hit in hits[:3]]


def main():

    queries = read_queries("eval_queries.txt")

    for query in queries:

        results = get_all_system_results(
            query,
            k=3
        )

        bm25_ids = extract_doc_ids(results["bm25"])
        minilm_ids = extract_doc_ids(results["minilm"])
        e5_ids = extract_doc_ids(results["e5"])
        bge_ids = extract_doc_ids(results["bge"])

        print("=" * 120)
        print(f"QUERY: {query}")
        print("-" * 120)

        COL1 = 12      # width of SYSTEM column
        COLW = 32      # width of each doc-id column

        print(
            f"{'SYSTEM':<{COL1}}"
            f"{'TOP1':<{COLW}}"
            f"{'TOP2':<{COLW}}"
            f"{'TOP3':<{COLW}}"
        )

        for system_name, ids in [
            ("BM25", bm25_ids),
            ("MiniLM", minilm_ids),
            ("E5", e5_ids),
            ("BGE", bge_ids)
        ]:
            print(
                f"{system_name:<{COL1}}"
                f"{ids[0] if len(ids) > 0 else '-':<{COLW}}"
                f"{ids[1] if len(ids) > 1 else '-':<{COLW}}"
                f"{ids[2] if len(ids) > 2 else '-':<{COLW}}"
            )

        print()


if __name__ == "__main__":
    main()