import data_extractor
import document_builder
import data_embedder
import retrieval
import sys

PRINT_DFS = False
# Run all the functions in sequence here
def main():
    print("0: Starting Synthea Data Ingestion...")
    
    tables, table_names = data_extractor.dataExtractor(PRINT_DFS)
    print(f"1: Synthea Extraction Done ({len(tables)} tables loaded).")

    documents = document_builder.documentBuilder(tables)
    print(f"2: Document Creation Done.")

    data_embedder.dataEmbedder(documents)
    print(f"3: Embedding Injection Done.")

if __name__ == "__main__":
    main()