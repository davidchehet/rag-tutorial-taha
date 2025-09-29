import chromadb
import subprocess
from pathlib import Path
from sentence_transformers import SentenceTransformer

def load_text_files(folder_path):
    """Loads all .txt files from a specified folder."""
    texts = []
    for file in Path(folder_path).glob("*.txt"):
        with open(file, "r", encoding="utf-8") as f:
            texts.append(f.read())
    return texts

def chunk_text(text, chunk_size=500, overlap=50):
    """Breaks text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def main():
    """
    Main function to set up the RAG chatbot and start the conversation.
    """
    # =================================================================
    # 1. ONE-TIME SETUP
    # =================================================================
    print("🤖 Setting up the chatbot... Please wait.")

    # --- Load Documents ---
    script_dir = Path(__file__).resolve().parent
    data_folder_path = script_dir / ".." / "data"
    docs = load_text_files(data_folder_path)
    if not docs:
        print("Error: No documents found. Please place .txt files in the 'data' folder.")
        return

    print(f"📚 Loaded {len(docs)} documents.")

    # --- Chunk Text ---
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_text(doc))
    print(f"🧩 Total chunks: {len(all_chunks)}")

    # --- Create Embeddings ---
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = embedder.encode(all_chunks, convert_to_numpy=True, show_progress_bar=True)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    
    # --- Store in Chroma ---
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="conversational_rag")
    chunk_ids = [f"chunk_{i}" for i in range(len(all_chunks))]
    collection.add(
        ids=chunk_ids,
        documents=all_chunks,
        embeddings=embeddings.tolist()
    )
    print("✅ Chatbot is ready! Type 'exit' or 'quit' to end the conversation.")
    print("-" * 50)

    # =================================================================
    # 2. CONVERSATIONAL LOOP
    # =================================================================
    while True:
        # --- Get User Input ---
        query = input("You: ")
        if not query or query.lower() in ['exit', 'quit']:
            print("🤖 Goodbye!")
            break

        # --- Retrieve Context ---
        query_embedding = embedder.encode([query], convert_to_numpy=True)[0]
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=3
        )

        # --- Generate Response ---
        if results["documents"]:
            context = "\n".join(results["documents"][0])
            prompt = f"Answer the question using only the following context:\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
            
            ollama_cmd = ["ollama", "run", "mistral", prompt]
            response = subprocess.run(ollama_cmd, capture_output=True, text=True)
            
            print(f"Bot: {response.stdout.strip()}")
        else:
            print("Bot: I'm sorry, I couldn't find any relevant information to answer your question.")
        print("-" * 50)

if __name__ == "__main__":
    main()