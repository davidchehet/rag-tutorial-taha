from pathlib import Path

def load_text_files(folder_path):
    texts = []
    for file in Path(folder_path).glob("*.txt"):
        with open(file, "r", encoding="utf-8") as f:
            texts.append(f.read())
    return texts

# Load Documents
docs = load_text_files("../data")
print(f"Loaded {len(docs)} documents.")