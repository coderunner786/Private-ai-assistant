import os
try:
    from langchain_chroma import Chroma
except Exception:
    from langchain_community.vectorstores import Chroma

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Define path configurations
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CHROMA_PATH = os.path.join(DATA_DIR, "chroma_db")

def query_rag_system(question: str) -> str:
    """
    Queries the persistent Chroma vector store for context, builds a context-aware 
    prompt, and passes it to the container-linked Ollama instance.
    """
    if not os.path.exists(CHROMA_PATH):
        raise FileNotFoundError(
            f"Chroma database path not found at {CHROMA_PATH}. "
            "Please run 'python src/vector_store.py' locally first."
        )

    # 1. Use the matching HuggingFace embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store= Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

   # Change host.docker.internal to localhost for this local run
    llm = ChatOllama(
        model="llama3.2:1b",
        base_url="http://localhost:11434",
        temperature=0.3
    )

    system_prompt = (
        "You are an expert technical assistant. Use the following pieces of retrieved "
        "context to answer the user's question. If you do not know the answer based "
        "strictly on the context, say that you do not have enough specific documentation "
        "to answer confidently. Do not invent details.\n\n"
        "Retrieved Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    print(f"[RAG Engine] Executing retrieval pipeline for query...")
    response = rag_chain.invoke({"input": question})
    
    return response.get("answer", "No answer generated.")