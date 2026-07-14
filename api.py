from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from src.rag_engine import query_rag_system

# 1. Initialize the FastAPI application
app = FastAPI(
    title="Local RAG API", 
    description="A production-ready API for querying our custom knowledge base."
)

# Serve the frontend directly from the project root
app.mount("/static", StaticFiles(directory="."), name="static")

# Add CORS middleware so browser-based frontends can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Define the Data Schemas using Pydantic
# This ensures that anyone sending data to our API sends it in the exact right format.
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str

# 3. Create the API Endpoint
@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest):
    """
    Accepts a JSON payload with a question, runs it through our local RAG pipeline, 
    and returns the LLM's generated answer.
    """
    print(f"\n[API] Received request: {payload.question}")
    
    try:
        # Hand the question off to the engine you built in Phase 1
        generated_answer = query_rag_system(payload.question)
        
        # Return the response as a clean JSON object
        return QueryResponse(answer=generated_answer)
        
    except Exception as e:
        # If anything crashes, return a clean 500 Internal Server Error
        print(f"[API Error] {str(e)}")
        raise HTTPException(status_code=500, detail="Internal Server Error during RAG execution.")

# 4. Create a simple health check endpoint
@app.get("/health")
def health_check():
    return {"status": "healthy", "model": "llama3.2:1b via Ollama"}

# 5. Serve the HTML UI at the root
@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)