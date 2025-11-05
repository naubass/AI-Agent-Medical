import os
import uuid
import logging
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from contextlib import asynccontextmanager

# import workflow
from app.agent_tools import initialize_tools
from app.workflow import create_triage_graph, create_or_scheduler_graph

load_dotenv()

# --- Konfigurasikan logging di ATAS ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Tentukan path absolut untuk file statis ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")


class TriageAgentState(BaseModel):
    message: str
    session_id: Optional[str] = None

class ORRequest(BaseModel):
    request_id: int

# Definisikan global
chat_sessions = {}
triage_app = None
or_scheduler_app = None

# --- KEMBALIKAN FUNGSI LIFESPAN ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Dijalankan sekali saat server FastAPI dimulai.
    Memuat model, inisialisasi koneksi, dan compile graph.
    """
    global triage_app, or_scheduler_app
    logging.info("--- Server Startup ---")
    
    try:
        logging.info("Initializing tools (LLM, RAG, DB, GSheets)...")
        # --- TANGKAP TOOLS YANG DIKEMBALIKAN ---
        llm_model, db_conn, triage_rag, or_rag, gsheets_client = initialize_tools()
        
        logging.info("Compiling LangGraphs...")
        # --- TERUSKAN LLM KE FUNGSI GRAPH ---
        triage_app = create_triage_graph(llm_model)
        or_scheduler_app = create_or_scheduler_graph(llm_model)
        
        logging.info("--- Graphs compiled. Server Ready. ---")
    
    except Exception as e:
        logging.error("--- FATAL STARTUP ERROR ---", exc_info=True)
        triage_app = None
        or_scheduler_app = None

    yield
    
    logging.info("--- Server Shutting Down ---")
    chat_sessions.clear()


app = FastAPI(
    title="AI Agent Medical", 
    version="0.1.0", 
    description="AI Agent Medical",
    # --- AKTIFKAN KEMBALI LIFESPAN ---
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rute API Anda
@app.post("/api/triage/chat")
def triage_chat(request: TriageAgentState):
    global chat_sessions, triage_app
    
    if not triage_app:
        logging.error("Triage graph not initialized (startup failed).")
        raise HTTPException(status_code=503, detail="Triage graph is not initialized yet. Check server startup logs.")

    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in chat_sessions:
        chat_sessions[session_id] = {"messages": [AIMessage(content="Halo! Saya adalah agen triase medis. Apa keluhan utama Anda hari ini?")]}
    
    chat_sessions[session_id]["messages"].append(HumanMessage(content=request.message))

    try:
        current_state = {"messages": chat_sessions[session_id]["messages"]}
        final_state = triage_app.invoke(current_state) 
        chat_sessions[session_id] = final_state
        agent_response = final_state["messages"][-1].content
        return {
            "response": agent_response,
            "session_id": session_id
        }
    except Exception as e:
        logging.error(f"Error invoking triage graph: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    
@app.post("/api/or-scheduler/run")
def run_or_scheduler(request: ORRequest):
    global or_scheduler_app

    if not or_scheduler_app:
        logging.error("OR Scheduler graph not initialized (startup failed).")
        raise HTTPException(status_code=503, detail="OR Scheduler graph is not initialized yet. Check server startup logs.")
    
    try:
        initial_state = {
            "request_id": request.request_id,
            "messages": [HumanMessage(content=f"Mulai proses penjadwalan untuk request ID {request.request_id}")]
        }
        log_messages = []
        logging.info(f"--- Running OR Scheduler for Request ID: {request.request_id} ---")
        
        for step in or_scheduler_app.stream(initial_state):
            node_name = list(step.keys())[0]
            node_output = step[node_name]
            logging.info(f"--- OR Scheduler Step: {node_name} ---")
            
            if "messages" in node_output and node_output["messages"]:
                last_message = node_output["messages"][-1]
                if isinstance(last_message, (HumanMessage, AIMessage)):
                    log_messages.append(f"{node_name}: {last_message.content}")
                else:
                    log_messages.append(f"{node_name}: (Tool Call/Result)")
            elif "error_message" in node_output and node_output["error_message"]:
                 log_messages.append(f"ERROR in {node_name}: {node_output['error_message']}")

        logging.info(f"--- OR Scheduler Run Finished ---")
        return {
            "status": "success",
            "log_messages": log_messages
        }
    except Exception as e:
        logging.error(f"Error invoking OR Scheduler graph: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

# Rute file statis di paling BAWAH
# --- GUNAKAN PATH ABSOLUT (STATIC_DIR) ---
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

# run app
if __name__ == "__main__":
    import uvicorn
    # --- Kembalikan ke uvicorn.run() sederhana ---
    uvicorn.run(app, host="0.0.0.0", port=8000)