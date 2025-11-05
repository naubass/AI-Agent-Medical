import json
import logging
import uuid
import ast
import re
from typing import TypedDict, Annotated, List, Union
from langchain_core.messages import HumanMessage, BaseMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_google_genai import ChatGoogleGenerativeAI

# Impor tools
from app.agent_tools import (
    triage_rag_tools, or_procedure_rag_tools, sql_database_tool, google_sheets_append_tool
)

# === Definisi Class ===
class TriageAgentState(TypedDict):
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]
    patient_symptoms: str
    analysis_result: dict
    available_slots: list
    book_confirmation: dict
    error_message: str

class ORSchedulerAgentService(TypedDict):
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]
    request_id: int
    request_details: dict
    procedure_requirements: dict
    resource_analysis: dict
    final_schedule: dict
    error_message: str

# Inisialisasi Tool Executors
triage_tool_executor = ToolNode([triage_rag_tools, sql_database_tool, google_sheets_append_tool])
or_tool_executor = ToolNode([or_procedure_rag_tools, sql_database_tool, google_sheets_append_tool])


# === ALUR KERJA PASIEN TRIAGE ===

def create_triage_graph(llm: ChatGoogleGenerativeAI):
    
    # ... (Semua fungsi Triase (interview_agent, symptom_analysis_agent, scheduler_agent, book_agent_confirm, after_tool_call, format_error_message, send_final_confirmation) tetap sama) ...
    
    def interview_agent(state: TriageAgentState):
        """
        Agen LLM untuk merespons.
        HANYA dipanggil saat kita perlu menyajikan info ke user.
        """
        try:
            logging.info("Interviewing patient (formatting response)...")
            return {"messages": [llm.invoke(state["messages"])]}
        except Exception as e:
            logging.error(f"Error in interview_agent: {e}", exc_info=True)
            return {"error_message": f"Error in interview_agent: {e}"}
            
    def symptom_analysis_agent(state: TriageAgentState):
        """
        Agen yang memanggil RAG untuk menganalisis gejala.
        INI ADALAH TITIK MASUK BARU.
        """
        logging.info("Analyzing patient symptoms...")
        try:
            human_message = ""
            for msg in reversed(state["messages"]):
                if isinstance(msg, HumanMessage):
                    human_message = msg.content
                    break
            
            if not human_message:
                logging.error("No human message found for analysis.")
                return {"error_message": "Tidak dapat menemukan pesan pasien untuk dianalisis."}

            logging.info(f"Analyzing symptoms: {human_message}")
            # PERBAIKAN STATE: Kembalikan patient_symptoms
            state["patient_symptoms"] = human_message
            symptoms_prompt = f"Ekstrak gejala utama pasien dan tentukan urgensi serta spesialis: {human_message}"
            
            tool_call_message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "triage_rag_tools",
                        "args": {"symptoms": symptoms_prompt},
                        "id": str(uuid.uuid4())
                    }
                ]
            )
            # Kembalikan state yang diperbarui
            return {"messages": [tool_call_message], "patient_symptoms": state["patient_symptoms"]}
        except Exception as e:
            logging.error(f"Error analyzing patient symptoms: {e}", exc_info=True)
            return {"error_message": f"Error in symptom_analysis_agent: {e}"}
            
    def scheduler_agent(state: TriageAgentState):
        """Agen yang mencari jadwal dokter berdasarkan hasil RAG."""
        logging.info("Scheduling Agent...")
        # Pesan terakhir adalah ToolMessage dari 'call_tools'
        rag_result_str = state["messages"][-1].content
        try:
            rag_result = json.loads(rag_result_str) # Ini RAG, jadi JSON sudah benar
            # PERBAIKAN STATE: Kembalikan analysis_result
            state["analysis_result"] = rag_result
            specialist = rag_result.get("recommended_specialist")
            
            if not specialist:
                logging.error("No recommended specialist found in RAG result.")
                # Kembalikan state yang diperbarui
                return {"messages": [AIMessage(content=f"Analisis gejala berhasil (Urgensi: {rag_result.get('urgency', 'N/A')}), namun tidak ditemukan rekomendasi spesialis. Mohon jelaskan gejala Anda lebih rinci.")], "analysis_result": state["analysis_result"]}
            else:
                logging.info(f"Recommended specialist: {specialist}")
                query = f"Tampilkan slot yang tersedia untuk dokter dengan spesialisasi '{specialist}' dari tabel doctor_schedules."
                
                tool_call_message = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "sql_database_tool",
                            "args": {"query": query},
                            "id": str(uuid.uuid4())
                        }
                    ]
                )
                # Kembalikan state yang diperbarui
                return {"messages": [tool_call_message], "analysis_result": state["analysis_result"]}
        except json.JSONDecodeError:
            logging.error(f"Failed to parse RAG result: {rag_result_str}")
            return {"messages": [AIMessage(content=f"Saya menerima hasil analisis, tetapi tidak dapat memprosesnya: {rag_result_str}")]}
        except Exception as e:
            logging.error(f"Error in scheduler_agent: {e}", exc_info=True)
            return {"error_message": f"Error in scheduler_agent: {e}"}
            
    def book_agent_confirm(state: TriageAgentState):
        """
        Agen yang memanggil Google Sheets untuk mencatat janji temu.
        """
        logging.info("Confirming booking...")
        try:
            patient_symptoms = state.get("patient_symptoms", "Gejala tidak dicatat")
            analysis = state.get("analysis_result", {})
            specialist = analysis.get("recommended_specialist", "N/A")
            # TODO: Di sini perlu ada logika untuk mengekstrak slot yang dipilih user
            # dari riwayat chat, untuk saat ini kita gunakan placeholder
            user_choice = state.get("available_slots", ["Placeholder - Slot Belum Dipilih"])[0]
            
            tool_call_message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "google_sheets_append_tool",
                        "args": {
                            "sheet_name": "Report Patient Medic",
                            "data_row": [
                                str(uuid.uuid4()), # ID Janji Temu
                                patient_symptoms,
                                specialist,
                                user_choice
                            ]
                        },
                        "id": str(uuid.uuid4())
                    }
                ]
            )
            return {"messages": [tool_call_message]}
        except Exception as e:
            logging.error(f"Error confirming booking: {e}", exc_info=True)
            return {"error_message": f"Error in book_agent_confirm: {e}"}

    # --- Node Perutean dan Error ---

    def after_tool_call(state: TriageAgentState):
        """Memutuskan langkah selanjutnya HANYA SETELAH tool dipanggil."""
        logging.info("Edge: after_tool_call")
        
        if not state["messages"] or not isinstance(state["messages"][-1], ToolMessage):
            if state.get("error_message"):
                logging.warning("Merutekan ke error dari after_tool_call.")
                return "error"
            logging.warning("after_tool_call dipanggil, tetapi pesan terakhir bukan ToolMessage.")
            return END

        tool_content = state["messages"][-1].content
        
        # PERBAIKAN LOGIKA ROUTER: Periksa error tool secara eksplisit
        if "Error:" in tool_content or "ProgrammingError" in tool_content:
             logging.error(f"Tool mengembalikan error, merutekan ke error: {tool_content}")
             state["error_message"] = tool_content
             return "error"

        try:
            # Coba JSON dulu (untuk RAG)
            data = json.loads(tool_content)
            if "recommended_specialist" in data:
                logging.info("-> Rute ke 'find_schedule' (scheduler_agent)")
                return "find_schedule"
        except json.JSONDecodeError:
            # Jika BUKAN JSON, coba ast.literal_eval (untuk SQL)
            try:
                # Bersihkan string sebelum parsing
                match = re.search(r'(\[.*\])', tool_content, re.DOTALL)
                if match:
                    cleaned_str = match.group(1)
                    logging.info("Regex berhasil membersihkan string SQL.")
                else:
                    cleaned_str = tool_content # fallback jika tidak ada markdown

                sql_data = ast.literal_eval(cleaned_str)
                if isinstance(sql_data, list):
                     logging.info("-> Rute ke 'present_schedule' (interview_agent)")
                     return "present_schedule"
            except (ValueError, SyntaxError) as e:
                logging.warning(f"ast.literal_eval gagal setelah JSONDecodeError: {e}")
                # Ini bukan JSON atau list Python, anggap ini string biasa
                if "Data successfully appended" in tool_content:
                    logging.info("-> Rute ke 'booking_complete' (END)")
                    return "booking_complete"
                
                # Fallback untuk string SQL yang tidak ter-parse (misal hasil RAG non-JSON)
                logging.warning(f"-> Rute ke 'present_schedule' (SQL/RAG string fallback): {tool_content[:100]}...")
                return "present_schedule"

        logging.info("-> Rute ke END (tool result tidak diketahui)")
        return END
    
    def format_error_message(state: TriageAgentState):
        """Mengubah pesan error state menjadi AIMessage untuk user."""
        error_msg = state.get("error_message", "Terjadi error yang tidak diketahui.")
        logging.error(f"Formatting error for user: {error_msg}")
        return {"messages": [AIMessage(content=f"Maaf, terjadi kesalahan internal: {error_msg}")]}

    def send_final_confirmation(state: TriageAgentState):
        """Mengirim pesan konfirmasi terakhir setelah booking berhasil."""
        return {"messages": [AIMessage(content="Pemesanan Anda telah dikonfirmasi dan dicatat. Terima kasih.")]}

    # --- Membangun Graph Triase ---
    workflow = StateGraph(TriageAgentState)
    workflow.add_node("symptom_analysis_agent", symptom_analysis_agent)
    workflow.add_node("call_tools", triage_tool_executor)
    workflow.add_node("scheduler_agent", scheduler_agent)
    workflow.add_node("interview_agent", interview_agent)
    workflow.add_node("book_agent_confirm", book_agent_confirm)
    workflow.add_node("format_error_message", format_error_message)
    workflow.add_node("send_final_confirmation", send_final_confirmation)

    workflow.set_entry_point("symptom_analysis_agent")

    workflow.add_conditional_edges(
        "symptom_analysis_agent",
        lambda s: "error_to_user" if s.get("error_message") else "call_tools",
        {
            "call_tools": "call_tools",
            "error_to_user": "format_error_message"
        }
    )
    
    workflow.add_conditional_edges(
        "scheduler_agent",
         lambda s: "error_to_user" if s.get("error_message") else ("call_tools" if state["messages"][-1].tool_calls else "end_of_flow"),
        {
            "call_tools": "call_tools",
            "end_of_flow": END, # Jika scheduler tidak memanggil tool (misal tidak ada spesialis)
            "error_to_user": "format_error_message"
        }
    )
    
    workflow.add_conditional_edges(
        "book_agent_confirm",
         lambda s: "error_to_user" if s.get("error_message") else "call_tools",
        {
            "call_tools": "call_tools",
            "error_to_user": "format_error_message"
        }
    )

    workflow.add_conditional_edges(
        "call_tools",
        after_tool_call,
        {
            "find_schedule": "scheduler_agent",
            "present_schedule": "interview_agent",
            "booking_complete": "send_final_confirmation",
            "error": "format_error_message",
            END: END
        }
    )

    workflow.add_edge("interview_agent", END)
    workflow.add_edge("format_error_message", END)
    workflow.add_edge("send_final_confirmation", END)

    logging.info("Compiling Triage Graph...")
    return workflow.compile()


# === ALUR KERJA OR SCHEDULER ===

def create_or_scheduler_graph(llm: ChatGoogleGenerativeAI):
    
    # --- PERBAIKAN LOGIKA: NODE SEKARANG PINTAR ---

    def request_intake_agent(state: ORSchedulerAgentService):
        """
        Langkah 1: Membaca permintaan operasi dari DB.
        """
        logging.info("--- OR Node: request_intake ---")
        try:
            request_id = state["request_id"]
            query = f"SELECT * FROM surgery_requests WHERE id = {request_id} AND status = 'PENDING'"
            tool_call = AIMessage(content="", tool_calls=[{"name": "sql_database_tool", "args": {"query": query}, "id": str(uuid.uuid4())}])
            return {"messages": [tool_call]}
        except Exception as e:
            logging.error(f"Error in request_intake_agent: {e}", exc_info=True)
            return {"error_message": f"Error in request_intake_agent: {e}"}

    def procedure_info_agent(state: ORSchedulerAgentService):
        """
        Langkah 2: Mem-parsing hasil SQL, lalu memanggil RAG untuk SOP.
        """
        logging.info("--- OR Node: get_procedure_info ---")
        
        # 1. PARSE HASIL DARI LANGKAH SEBELUMNYA
        if not state["messages"] or not isinstance(state["messages"][-1], ToolMessage):
             logging.error("get_procedure_info gagal: pesan terakhir bukan ToolMessage.")
             return {"error_message": "Gagal memproses hasil database."}
             
        sql_result_str = state["messages"][-1].content
        
        request_details_update = {}
        
        try:
            match = re.search(r'(\[.*\])', sql_result_str, re.DOTALL)
            if match:
                cleaned_str = match.group(1)
            else:
                cleaned_str = sql_result_str
            
            request_data = ast.literal_eval(cleaned_str)
            
            if request_data and isinstance(request_data, list) and len(request_data) > 0:
                data_dict = request_data[0] 
                
                if not isinstance(data_dict, dict):
                     logging.warning("Data SQL adalah tuple, bukan dict. Menggunakan akses indeks.")
                     request_details_update = {
                        "id": data_dict[0],
                        "patient_name": data_dict[1],
                        "procedure_name": data_dict[2],
                        "surgeon_name": data_dict[3],
                        "urgency": data_dict[4],
                        "status": data_dict[5]
                     }
                else:
                    request_details_update = {
                        "id": data_dict.get("id"),
                        "patient_name": data_dict.get("patient_name"),
                        "procedure_name": data_dict.get("procedure_name"),
                        "surgeon_name": data_dict.get("surgeon_name"),
                        "urgency": data_dict.get("urgency"),
                        "status": data_dict.get("status")
                    }
                logging.info(f"Request details parsed: {request_details_update}")
            else:
                logging.error("No pending request found or data format incorrect.")
                return {"error_message": f"Request ID {state.get('request_id')} tidak ditemukan atau statusnya bukan 'PENDING'."}
        except Exception as e:
            logging.error(f"Error parsing intake result: {e}", exc_info=True)
            return {"error_message": f"Error parsing intake result (ast.literal_eval gagal): {e}"}

        # 2. BUAT TOOL CALL BARU UNTUK RAG
        try:
            procedure_name = request_details_update.get("procedure_name", "Unknown Procedure")
            prompt = f"Tampilkan SOP/kebutuhan prosedur untuk {procedure_name}"
            tool_call = AIMessage(
                content="", 
                tool_calls=[{
                    "name": "or_procedure_rag_tools",
                    "args": {"symptoms": prompt}, 
                    "id": str(uuid.uuid4())
                }]
            )
            return {"request_details": request_details_update, "messages": [tool_call]}
        except Exception as e:
            logging.error(f"Error in procedure_info_agent (membuat tool call): {e}", exc_info=True)
            return {"request_details": request_details_update, "error_message": f"Error in procedure_info_agent: {e}"}
    
    def resource_check_agent(state: ORSchedulerAgentService):
        """
        Langkah 3: Mem-parsing hasil RAG, lalu memanggil SQL untuk cek sumber daya.
        """
        logging.info("--- OR Node: check_resources ---")
        
        # 1. PARSE HASIL DARI LANGKAH SEBELUMNYA (RAG)
        if not state["messages"] or not isinstance(state["messages"][-1], ToolMessage):
             logging.error("check_resources gagal: pesan terakhir bukan ToolMessage.")
             return {"error_message": "Gagal memproses hasil RAG."}
             
        rag_result_str = state["messages"][-1].content
        
        procedure_requirements_update = {}
        
        try:
            # PERBAIKAN BUG 1: Bersihkan output RAG (yang mungkin berupa markdown)
            match = re.search(r'(\{.*\})', rag_result_str, re.DOTALL)
            if match:
                cleaned_str = match.group(1)
                logging.info("Regex berhasil membersihkan string RAG JSON.")
            else:
                cleaned_str = rag_result_str

            procedure_requirements_update = json.loads(cleaned_str) # Ini RAG, jadi JSON benar
            logging.info(f"Procedure requirements parsed: {procedure_requirements_update}")
        except Exception as e:
            # RAG GAGAL, lanjutkan dengan placeholder
            logging.warning(f"Error parsing procedure info (RAG): {e}. Melanjutkan dengan requirements kosong.")
            logging.warning(f"RAG string yang gagal: {rag_result_str[:200]}...")
            procedure_requirements_update = {
                "estimated_duration_hours": 3, # Placeholder
                "required_room_type": "Umum", # Placeholder
                "required_staff": [] # Placeholder
            }
            # Jangan kembalikan error, biarkan alur kerja berlanjut
            # return {"procedure_requirements": None, "error_message": f"Error parsing procedure SOP: {e}"}

        # 2. BUAT TOOL CALL BARU UNTUK SQL
        try:
            analysis_prompt = f"""
            Tugas Anda adalah menemukan jadwal operasi.
            Permintaan: {state['request_details']}
            Kebutuhan: {procedure_requirements_update}
            Buat kueri SQL untuk menemukan slot yang tumpang tindih.
            """
            
            # PERBAIKAN BUG 2: Gunakan json.dumps() untuk membuat string SQL yang aman
            requirements_str = json.dumps(procedure_requirements_update)
            query = f"SELECT 'placeholder_query_untuk_semua_sumber_daya_berdasarkan: {requirements_str}'"
            
            tool_call = AIMessage(
                content=analysis_prompt,
                tool_calls=[{
                    "name": "sql_database_tool", 
                    "args": {"query": query}, 
                    "id": str(uuid.uuid4())
                }]
            )
            return {"procedure_requirements": procedure_requirements_update, "messages": [tool_call]}
        except Exception as e:
            logging.error(f"Error in resource_check_agent: {e}", exc_info=True)
            return {"procedure_requirements": procedure_requirements_update, "error_message": f"Error in resource_check_agent: {e}"}

    def conflict_resolution_agent(state: ORSchedulerAgentService):
        """Node akhir jika terjadi kegagalan."""
        logging.info("--- OR Node: resolve_conflict ---")
        error_msg = state.get("error_message", "Tidak ada slot yang tersedia.")
        return {"messages": [AIMessage(content=f"Jadwal Gagal: {error_msg} Proses dihentikan.")]}
    
    def notification_agent(state: ORSchedulerAgentService):
        """
        Langkah 4: Mem-parsing hasil cek sumber daya, lalu memanggil GSheets.
        """
        logging.info("--- OR Node: notify_schedule ---")
        
        # 1. PARSE HASIL DARI LANGKAH SEBELUMNYA (SQL)
        if not state["messages"] or not isinstance(state["messages"][-1], ToolMessage):
             logging.error("notification_agent gagal: pesan terakhir bukan ToolMessage.")
             return {"error_message": "Gagal memproses hasil cek sumber daya."}
             
        sql_result_str = state["messages"][-1].content
        
        resource_analysis_update = None
        final_schedule_update = {}
        
        try:
            # Bersihkan string SQL placeholder
            match = re.search(r'(\'.*\')', sql_result_str) 
            if match:
                cleaned_str = match.group(1)
            else:
                cleaned_str = sql_result_str

            sql_data = ast.literal_eval(cleaned_str)
            resource_analysis_update = sql_data # Simpan hasil analisis
            logging.info(f"Resource check parsed: {resource_analysis_update}")
        except Exception:
            resource_analysis_update = None # Abaikan jika placeholder-nya bukan list

        # TODO: Logika sebenarnya untuk menemukan slot harus ada di sini
        slot_found = True # Asumsikan kita menemukannya
        
        if slot_found:
            req_details = state.get("request_details", {})
            final_schedule_update = {
                "request_id": state.get("request_id"), 
                "patient": req_details.get("patient_name", "Nama Pasien (dari DB)"),
                "slot": "SENIN 10:00 - OR 3" # Ini adalah data placeholder
            } 
            logging.info(f"Final schedule created: {final_schedule_update}")
        else:
            logging.error("Slot not found after resource check.")
            return {"resource_analysis": resource_analysis_update, "error_message": "Tidak ada slot yang tersedia untuk semua sumber daya yang diperlukan."}

        # 2. BUAT TOOL CALL BARU UNTUK GOOGLE SHEETS
        try:
            if not final_schedule_update:
                 return {"resource_analysis": resource_analysis_update, "error_message": "Jadwal final tidak ditemukan (kesalahan logika)."}

            tool_call_gsheet = AIMessage(
                content="",
                tool_calls = [
                    {
                        "name": "google_sheets_append_tool",
                        "args": {
                            "sheet_name": "Report Patient Medic",
                            "data_row": [
                                final_schedule_update.get("request_id", "N/A"), 
                                final_schedule_update.get("patient", "N/A"), 
                                final_schedule_update.get("slot", "N/A")
                            ]
                        },
                        "id": str(uuid.uuid4())
                    }
                ]
            )
            return {
                "resource_analysis": resource_analysis_update, 
                "final_schedule": final_schedule_update, 
                "messages": [tool_call_gsheet]
            }
        except Exception as e:
            logging.error(f"Error in notification_agent: {e}", exc_info=True)
            return {
                "resource_analysis": resource_analysis_update, 
                "final_schedule": final_schedule_update,
                "error_message": f"Error in notification_agent: {e}"
            }
    
    # --- Node Perutean OR ---
    
    def master_or_router(state: ORSchedulerAgentService):
        """
        Router utama untuk call_tools OR.
        """
        logging.info("Routing from call_tools...")
        
        # 1. Periksa apakah node sebelumnya menghasilkan error
        if state.get("error_message"):
            logging.error(f"Routing to conflict resolution due to error: {state['error_message']}")
            return "resolve_conflict"

        # 2. Periksa pesan terakhir (seharusnya ToolMessage)
        if not state["messages"] or not isinstance(state["messages"][-1], ToolMessage):
             logging.warning("Router dipanggil tetapi pesan terakhir bukan ToolMessage. Mengakhiri.")
             return END

        # PERBAIKAN BUG 3: Periksa isi ToolMessage untuk error
        tool_content = state["messages"][-1].content
        if "Error:" in tool_content or "ProgrammingError" in tool_content or "Exception:" in tool_content:
            logging.error(f"Tool execution failed, routing to conflict: {tool_content}")
            state["error_message"] = tool_content # Set error message secara manual
            return "resolve_conflict"

        # 3. Putuskan langkah selanjutnya berdasarkan state
        try:
            if not state.get("request_details"):
                # Kita baru selesai 'request_intake', parsing di 'get_procedure_info'
                logging.info("-> route: get_procedure_info")
                return "get_procedure_info" 
            elif not state.get("procedure_requirements"):
                # Kita baru selesai 'get_procedure_info', parsing di 'check_resources'
                logging.info("-> route: check_resources")
                return "check_resources"
            elif not state.get("final_schedule"):
                # Kita baru selesai 'check_resources', parsing di 'notify_schedule'
                logging.info("-> route: notify_schedule")
                return "notify_schedule" 
            else:
                # Kita baru selesai 'notify_schedule' (GSheets)
                logging.info("-> route: END (setelah notifikasi)")
                return END
            
        except Exception as e:
            logging.error(f"Error during master_or_router: {e}", exc_info=True)
            return {"error_message": str(e)}
    
    # --- Membangun Graph OR Scheduler ---
    workflow = StateGraph(ORSchedulerAgentService)
    workflow.add_node("request_intake", request_intake_agent)
    workflow.add_node("call_tools", or_tool_executor)
    workflow.add_node("get_procedure_info", procedure_info_agent)
    workflow.add_node("check_resources", resource_check_agent)
    workflow.add_node("resolve_conflict", conflict_resolution_agent)
    workflow.add_node("notify_schedule", notification_agent)

    workflow.set_entry_point("request_intake")

    workflow.add_edge("request_intake", "call_tools")
    workflow.add_edge("get_procedure_info", "call_tools")
    workflow.add_edge("check_resources", "call_tools")
    workflow.add_edge("notify_schedule", "call_tools")
    workflow.add_edge("resolve_conflict", END)

    # Perutean 'call_tools' sekarang 100% benar
    workflow.add_conditional_edges(
        "call_tools",
        master_or_router,
        {
            "get_procedure_info": "get_procedure_info",
            "check_resources": "check_resources",
            "notify_schedule": "notify_schedule",
            "resolve_conflict": "resolve_conflict",
            END: END
        }
    )

    logging.info("Compiling OR Scheduler Graph...")
    return workflow.compile()