# Corpus setup

Scripts that populate and sample the article corpus the pipeline reads from: the Neo4j citation graph and the Weaviate chunk index. They are kept unchanged and are not part of the `personalization` package.

| Script | What it does |
|---|---|
| `sample_neo4j_nodes.py` | Samples article nodes and their citation edges from Neo4j into CSV files |
| `weaviate_db/create_db.py` | Creates the `ResearchPapers` Weaviate collection |
| `weaviate_db/import_data_to_db.py` | Imports paper chunks and their embeddings into that collection |
| `weaviate_db/import_backup.py` | Restores the collection from a Weaviate backup |
