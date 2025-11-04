import os
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

# import workflow
from app.agent_tools import initialize_tools
from app.workflow import create_triage_graph, create_or_scheduler_graph

load_dotenv()

class TriageAgentState(BaseModel):
    message: str
    session_id: Optional[str] = None

class ORRequest(BaseModel):
    request_id: int

app = FastAPI(title="AI Agent Medical", version="0.1.0", description="AI Agent Medical")

chat_sessions = {}
triage_app = None
or_scheduler_app = None

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# static file for index.html
app.mount("/", StaticFiles(directory="static"), name="static")

@app.on_event("startup")
def startup_event():
    """
    Fungsi ini dijalankan sekali saat server FastAPI dimulai.
    Kita gunakan untuk memuat model, menginisialisasi koneksi, dan meng-compile graph.
    """
    global triage_app, or_scheduler_app
    print("Server startup...")
    print("Initializing tools (LLM, RAG, DB, GSheets)...")
    initialize_tools()
    
    print("Compiling LangGraphs...")
    triage_app = create_triage_graph()
    or_scheduler_app = create_or_scheduler_graph()
    
    print("Graphs compiled. Server ready.")

@app.get("/")
def read_root():
    return {"message": "Hospital Multi-Agent API is running."}

@app.post("/api/triage/chat")
def triage_chat(request: TriageAgentState):
    """
    Endpoint utama untuk alur kerja Triase Pasien.
    Menerima pesan dari user dan mengembalikannya ke LangGraph.
    """
    global chat_sessions, triage_app
    
    if not triage_app:
        raise HTTPException(status_code=503, detail="Triage graph is not initialized yet.")

    session_id = request.session_id or str(uuid.uuid4())

    # dapatkan riwayat dari session id
    if session_id not in chat_sessions:
        chat_sessions[session_id] = {"messages": [AIMessage(content="Halo! Saya adalah agen triase medis. Apa keluhan utama Anda hari ini?")]}
    
    # Tambahkan pesan baru dari user
    chat_sessions[session_id]["messages"].append(HumanMessage(content=request.message))

    try:
        # Buat state awal
        current_state = {"messages": chat_sessions[session_id]["messages"]}
        
        # Panggil graph
        final_state = triage_app.invoke(current_state)
        
        # Simpan state/riwayat terbaru
        chat_sessions[session_id] = final_state
        
        # Ambil pesan terakhir dari agen untuk dikirim ke user
        agent_response = final_state["messages"][-1].content
        
        return {
            "response": agent_response,
            "session_id": session_id
        }

    except Exception as e:
        print(f"Error invoking triage graph: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/api/or-scheduler/run")
def run_or_scheduler(request: ORRequest):
    """
    Endpoint untuk memicu alur kerja Penjadwal OR.
    """
    global or_scheduler_app

    if not or_scheduler_app:
        raise HTTPException(status_code=503, detail="OR Scheduler graph is not initialized yet.")
    
    try:
        intial_state = {
            "request_id": request.request_id,
            "messages": [HumanMessage(content=f"Mulai proses penjadwalan untuk request ID {request.request_id}")]
        }

        # gunakan log messages
        log_messages = []
        for step in or_scheduler_app.stream(intial_state):
            node_name = list(step.keys())[0]
            node_output = step[node_name]
            
            print(f"--- OR Scheduler Step: {node_name} ---")
            
            if "messages" in node_output:
                log_messages.append(node_output["messages"][-1].content)
        
        return {
            "status": "success",
            "log_messages": log_messages
        }
    except Exception as e:
        print(f"Error invoking OR Scheduler graph: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# run app
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

