import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
try:
    from langchain_chroma import Chroma
except Exception:
    from langchain_community.vectorstores import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    from langchain_community.embeddings import HuggingFaceEmbeddings

# Define path configurations
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CHROMA_PATH = os.path.join(DATA_DIR, "chroma_db")

def build_vector_database():
    """
    Loads text documents, converts them into embeddings using HuggingFace,
    and stores them in a persistent Chroma vector database.
    """
    print("[Vector Store] Starting document ingestion pipeline...")

    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"[Vector Store] Created missing data directory at: {DATA_DIR}")
        return

    loader = DirectoryLoader(DATA_DIR, glob="*.txt", loader_cls=TextLoader)
    documents = loader.load()
    
    if not documents:
        print("[Vector Store] Warning: No text documents found.")
        return
        
    print(f"[Vector Store] Successfully loaded {len(documents)} document(s).")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    print(f"[Vector Store] Split documents into {len(chunks)} text chunks.")

    # 1. Use HuggingFace for Embeddings (No network ports required)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("[Vector Store] Generating embeddings and building Chroma database...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    
    print(f"[Vector Store] Pipeline complete. DB successfully persisted to: {CHROMA_PATH}")

if __name__ == "__main__":
    build_vector_database()