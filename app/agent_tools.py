import os
import gspread
import logging
from oauth2client.service_account import ServiceAccountCredentials
from langchain_core.tools import Tool, tool
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
import mysql.connector

# set env
from dotenv import load_dotenv
load_dotenv()

# --- Konfigurasikan logging di ATAS ---
# Ini akan menangani semua logging untuk aplikasi
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# set connection (globals, tapi diinisialisasi oleh fungsi)
llm = None
triage_retriever = None
or_procedure_retriever = None
db = None
google_sheets_client = None

def initialize_tools():
    """
    Fungsi ini dipanggil oleh server.py saat startup untuk 
    menginisialisasi semua koneksi dan model.
    INI SEKARANG MENGEMBALIKAN TOOLS.
    """
    global llm, triage_retriever, or_procedure_retriever, db, google_sheets_client

    # set llm
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

    # setting embedding
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # initialisasi RAG FAISS
    try:
        triage_db = FAISS.load_local("faiss_index_triage", embeddings, allow_dangerous_deserialization=True)
        triage_retriever = triage_db.as_retriever(search_kwargs={"k": 3})
        logging.info("RAG FAISS for triage protocols loaded successfully.")
    except Exception as e:
        logging.error(f"Error loading RAG FAISS for triage protocols: {e}")
        raise # Re-raise error untuk menghentikan startup

    try:
        or_db = FAISS.load_local("faiss_index_or_procedures", embeddings, allow_dangerous_deserialization=True)
        or_procedure_retriever = or_db.as_retriever(search_kwargs={"k": 3})
        logging.info("RAG FAISS for OR procedures loaded successfully.")
    except Exception as e:
        logging.error(f"Error loading RAG FAISS for OR procedures: {e}")
        raise # Re-raise error

    # initialisasi SQL database
    try:
        db = SQLDatabase.from_uri("mysql+mysqlconnector://root@localhost/rumah_sakit")
        logging.info("SQL database loaded successfully.")
    except Exception as e:
        logging.error(f"Error loading SQL database: {e}")
        raise # Re-raise error

    # initialisasi google sheets
    try:
        scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
        creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        if not creds_path:
            raise ValueError("GOOGLE_APPLICATION_CREDENTIALS env variable not set.")
        creds = ServiceAccountCredentials.from_json_keyfile_name(creds_path, scope)
        google_sheets_client = gspread.authorize(creds)
        logging.info("Google Sheets client initialized successfully.")
    except Exception as e:
        logging.error(f"Error initializing Google Sheets client: {e}")
        raise # Re-raise error

    # --- PERBAIKAN UTAMA: Kembalikan semua tools yang telah diinisialisasi ---
    return llm, db, triage_retriever, or_procedure_retriever, google_sheets_client

# 
# --- Pastikan sisa tools Anda benar ---
# 
@tool
def triage_rag_tools(symptoms: str) -> str:
    """
    Fungsi ini dipanggil oleh agent.py untuk menjawab pertanyaan tentang triage protocols.
    """
    if not triage_retriever:
        logging.error("RAG FAISS for triage protocols not loaded.")
        return "Error: RAG FAISS for triage protocols not loaded."
    if not llm:
        logging.error("LLM not initialized.")
        return "Error: LLM not initialized."
    
    prompt = ChatPromptTemplate.from_template("""
    **Instruksi Ketat: Jawab HANYA berdasarkan Konteks yang disediakan.**
    Anda adalah asisten medis yang tugasnya adalah mencocokkan gejala pasien dengan protokol triase.
    
    **Konteks (Protokol Triase):**
    {context}
    
    **Gejala Pasien:** {input}
    
    **Tugas Anda:**
    1.  Periksa **HANYA** dokumen di **Konteks**.
    2.  Temukan protokol yang paling cocok dengan Gejala Pasien.
    3.  Ekstrak "urgency" dan "recommended_specialist" dari protokol tersebut.
    4.  **PENTING: Jika tidak ada protokol di Konteks yang cocok, JANGAN MENEBAK.** Kembalikan "urgency": "Tidak Diketahui" dan "recommended_specialist": null.
    
    Jawaban (HANYA format JSON):
    {{
      "urgency": "Tinggi/Sedang/Rendah/Tidak Diketahui",
      "recommended_specialist": "Nama Spesialisasi" | null
    }}
    """)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever_chain = create_retrieval_chain(triage_retriever, document_chain)
    response = retriever_chain.invoke({"input": symptoms})
    return response["answer"]


@tool
def or_procedure_rag_tools(symptoms: str) -> str:
    """
    Fungsi ini dipanggil oleh agent.py untuk menjawab pertanyaan tentang OR procedures.
    """
    if not or_procedure_retriever:
        logging.error("RAG FAISS for OR procedures not loaded.")
        return "Error: RAG FAISS for OR procedures not loaded."
    if not llm:
        logging.error("LLM not initialized.")
        return "Error: LLM not initialized."
    
    prompt = ChatPromptTemplate.from_template("""
    Ekstrak detail SOP untuk prosedur operasi berikut.
    
    Konteks:
    {context}
    
    Nama Prosedur: {input}
    
    Jawaban (format JSON):
    {{
      "estimated_duration_hours": int,
      "required_room_type": "Tipe Ruangan",
      "required_staff": [
        {{"role": "Nama Role", "specialization": "Nama Spesialisasi", "count": int}}
      ]
    }}
    """)
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever_chain = create_retrieval_chain(or_procedure_retriever, document_chain)
    response = retriever_chain.invoke({"input": symptoms})
    return response["answer"]


@tool
def sql_database_tool(query: str) -> str:
    """
    Gunakan tool ini untuk menjalankan kueri SQL ke database rumah sakit.
    """
    if not db:
        logging.error("SQL database not loaded. Please initialize the tools first.")
        return "SQL database not loaded. Please initialize the tools first."
    try:
        response = db.run(query)
        return response
    except Exception as e:
        logging.error(f"Error executing SQL query: {e}")
        return f"Error executing SQL query: {e}"
    
@tool
def google_sheets_append_tool(sheet_name: str, data_row: list) -> str:
    """
    Gunakan tool ini untuk menambahkan satu baris data ke Google Sheet.
    """
    if not google_sheets_client:
        return "Error: Google Sheets client is not initialized."
    try:
        sheet = google_sheets_client.open(sheet_name).sheet1
        sheet.append_row(data_row)
        return f"Data successfully appended to {sheet_name}."
    except Exception as e:
        return f"Error appending to Google Sheet: {e}"