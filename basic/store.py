import chromadb
client = chromadb.Client()

collection = client.create_collection(name="local_rag")
for i, chunk in enumerate(all_chunks):
    collection.add(
        ids=[f"chunk_{i}"],
        documents=[chunk],
        embeddings=[embeddings[i]]
    )
print("Chunks stored in Chroma")