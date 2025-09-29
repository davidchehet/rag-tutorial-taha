# Run this code to test the system
# This is merging of all other files
import chromadb
import subprocess
from pathlib import Path
from sentence_transformers import SentenceTransformer

def load_text_files(folder_path):
    texts = []
    for file in Path(folder_path).glob("*.txt"):
        with open(file, "r", encoding="utf-8") as f:
            texts.append(f.read())
    return texts

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# Load Documents
script_dir = Path(__file__).resolve().parent
data_folder_path = script_dir / ".." / "data"
docs = load_text_files(data_folder_path)
print(f"Loaded {len(docs)} documents.")

# Break the text into chunks
all_chunks = []
for doc in docs:
    all_chunks.extend(chunk_text(doc))

print(f"Total chunks: {len(all_chunks)}")

# Create embeddings
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = embedder.encode(all_chunks, convert_to_numpy=True, show_progress_bar=True)
print(f"Created embeddings with shape: {embeddings.shape}")

# Store in Chroma
client = chromadb.Client()
collection = client.create_collection(name="local_rag")
for i, chunk in enumerate(all_chunks):
    collection.add(
        ids=[f"chunk_{i}"],
        documents=[chunk],
        embeddings=[embeddings[i]]
    )
#print("Chunks stored in Chroma")

# Query + Retrieval
query = "Who were the primary world leaders on both sides in World War 2?"
query_embedding = embedder.encode([query], convert_to_numpy=True)[0]
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

for i, doc in enumerate(results["documents"][0]):
    print(f"Result {i+1}: {doc}\n")

# Generate Answer with Ollama
context = "\n".join(results["documents"][0])
prompt = f"Answer the question using only the following context:\n{context}\n\nQuestion: {query}\nAnswer:"
ollama_cmd = ["ollama", "run", "mistral", prompt] #or your specific model
response = subprocess.run(ollama_cmd, capture_output=True, text=True)
print("LLM Response:\n", response.stdout)