import json
import logging
from typing import TypedDict, Annotated, List, Union
from langchain_core.messages import HumanMessage, BaseMessage, AIMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_google_genai import ChatGoogleGenerativeAI

# import tools
from app.agent_tools import (llm, triage_rag_tools, or_procedure_rag_tools, sql_database_tool, google_sheets_append_tool)

# class definitions
class TriageAgentState(TypedDict):
    message: Annotated[List[BaseMessage], lambda x, y: x + y]
    patient_symptoms: str
    analysis_result: dict
    available_slots: list
    book_confimation: dict

class ORSchedulerAgentService(TypedDict):
    message: Annotated[List[BaseMessage], lambda x, y: x + y]
    request_id: int
    request_details: dict
    procedure_requirements: dict
    resource_analysis: dict
    final_schedule: dict
    error_message: str

triage_tool_executor = ToolNode([triage_rag_tools, sql_database_tool, google_sheets_append_tool])
or_tool_executor = ToolNode([or_procedure_rag_tools, sql_database_tool, google_sheets_append_tool])

# alur kerja graph pasien triage
def create_triage_graph():
    # node alur graph
    def interview_agent(state: TriageAgentState):
        """
        Agent untuk interview pasien
        """
        try:
            logging.info("Interviewing patient...")
            return {"messages": [llm.invoke(state["messages"])]}
        except Exception as e:
            logging.error(f"Error interviewing patient: {e}")
            return {"error": f"Error interviewing patient: {e}"}
        
    def symptom_analysis_agent(state: TriageAgentState):
        """
        Agen yang memanggil RAG untuk menganalisis gejala.
        """
        logging.info("Analyzing patient symptoms...")
        
        try:
            symptoms = state.get("patient_symptoms")

            if not symptoms:
                symptoms_prompt = "Ekstrak gejala utama pasien dari riwayat obrolan ini."
            else:
                symptoms_prompt = f"Ekstrak gejala utama pasien dari riwayat obrolan ini: {symptoms}"

            tool_call_message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "tool_name": "triage_rag_tools",
                        "tool_input": symptoms_prompt
                    }
                ]
            )
            return {"messages": [tool_call_message]}
        except Exception as e:
            logging.error(f"Error analyzing patient symptoms: {e}")
            return {"error": f"Error analyzing patient symptoms: {e}"}
    
    def call_tools(state: TriageAgentState):
        """Fungsi pembantu untuk mengeksekusi tool calls."""
        logging.info("Calling tools...")
        last_message = state["messages"][-1]
        tool_messages = []

        try:
            if hasattr(last_message, "tool_calls"):
                for tool_call in last_message.tool_calls:
                    logging.info(f"Executing tool: {tool_call['name']} with args {tool_call['args']}")
                    response = triage_tool_executor.invoke(tool_call)
                    tool_messages.append(
                        ToolMessage(content=str(response), tool_call_id=tool_call["id"])
                    )
            
            return {"messages": tool_messages}
        except Exception as e:
            logging.error(f"Error calling tools: {e}")
            return {"error": f"Error calling tools: {e}"}
        
    def scheduler_agent(state: TriageAgentState):
        """Agen yang mencari jadwal dokter berdasarkan hasil RAG."""
        logging.info("Scheduling Agent...")
        rag_result_str = state["messages"][-1].content
        try:
            rag_result = json.loads(rag_result_str)
            state["analysis_result"] = rag_result
            specialist = rag_result["recommended_specialist"]

            if not specialist:
                logging.error("No recommended specialist found in RAG result.")
                return {"error": "No recommended specialist found in RAG result."}
            else:
                logging.info(f"Recommended specialist: {specialist}")
                query = f"Tampilkan slot yang tersedia untuk dokter dengan spesialisasi '{specialist}' dari tabel doctor_schedules."

                tool_call_message = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "tool_name": "sql_database_tool",
                            "tool_input": query
                        }
                    ]
                )
                return {"messages": [tool_call_message]}
        except Exception as e:
            logging.error(f"Error scheduling: {e}")
            error_msg = HumanMessage(content=f"Error: {e}. Tidak bisa melanjutkan penjadwalan.")
            return {"error": f"Error scheduling: {error_msg}"}
        
    def book_agent_confirm(state: TriageAgentState):
        """Agen yang memanggil RAG untuk memeriksa konfirmasi pemesanan."""
        logging.info("Confirming booking...")
        try:
            confirmation_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "tool_name": "google_sheets_append_tool",
                        "tool_input": "Log Janji Temu"
                    }
                ]
            )
            return {"messages": [confirmation_msg]}
        except Exception as e:
            logging.error(f"Error confirming booking: {e}")
            return {"error": f"Error confirming booking: {e}"}
        
    # logika edges percakapan
    def extract_symptoms(state: TriageAgentState):
        """
        Setelah pesan pertama, ekstrak gejala dan putuskan 
        apakah akan lanjut bertanya atau analisis.
        """
        logging.info("Extracting symptoms...")
        last_message = state["messages"][-1].content
        if isinstance(last_message, str):
            state["patient_symptoms"] = last_message
            return "analyze_symptoms"
        else:
            return END
    
    def after_tool_call(state: TriageAgentState):
        """Memutuskan langkah selanjutnya setelah tool dipanggil."""
        print("--- Edge: after_tool_call ---")
        last_tool_message = state["messages"][-1]

        # jika ini adalah hasil analisis gejala
        if "analysis_result" in last_tool_message.content:
            return "find_schedule"
        # jika ini adalah hasil penjadwalan
        elif "available_slots" in last_tool_message.content:
            state["available_slots"] = [last_tool_message.content] # Placeholder
            return "present_schedule"
        else:
            return END
        
    
    # bangun workflow graph
    workflow = StateGraph(TriageAgentState)

    workflow.add_node("interview_agent", interview_agent)
    workflow.add_node("symptom_analysis_agent", symptom_analysis_agent)
    workflow.add_node("call_tools", call_tools)
    workflow.add_node("scheduler_agent", scheduler_agent)
    workflow.add_node("book_agent_confirm", book_agent_confirm)

    # entry point
    workflow.set_entry_point("interview_agent")

    # alur
    workflow.add_conditional_edges(
        "call_tools",
        after_tool_call,
        {
            "find_schedule": "scheduler_agent",
            "present_schedule": "interview_agent", # Kembali ke user untuk memilih
            END: END
        }
    )

    workflow.add_edge("scheduler_agent", "call_tools")
    workflow.add_edge("book_agent_confirm", END)

    # compile agent workflow
    return workflow.compile()

# alur kerja graph OR Scheduler
def create_or_scheduler_graph():
    # node definitions
    def request_intake_agent(state: ORSchedulerAgentService):
        """Membaca permintaan operasi dari Google Sheet atau DB."""
        logging.info("Requesting patient intake...")
        try:
            request_id = state["request_id"]
            query = f"SELECT * FROM surgery_requests WHERE id = {request_id} AND status = 'PENDING'"
            tool_call = AIMessage(content="", tool_calls=[{"name": "sql_database_tool", "args": {"query": query}}])
            return {"messages": [tool_call]}
        except Exception as e:
            logging.error(f"Error requesting patient intake: {e}")
            return {"error": f"Error requesting patient intake: {e}"}

    def call_or_tools(state: ORSchedulerAgentService):
        """Eksekusi OR tools."""
        logging.info("Calling OR tools...")
        last_message = state["messages"][-1]
        tool_messages = []

        try:
            for tool_call in last_message.tool_calls:
                print(f"Executing tool: {tool_call['name']} with args {tool_call['args']}")
                response = or_tool_executor.invoke(tool_call)
                tool_messages.append(
                    ToolMessage(content=str(response), tool_call_id=tool_call["id"])
                )
            return {"messages": tool_messages}
        except Exception as e:
            logging.error(f"Error calling tools: {e}")
            return {"error": f"Error calling tools: {e}"}
    
    def procedure_info_agent(state: ORSchedulerAgentService):
        """Mendapatkan SOP/kebutuhan prosedur dari RAG."""
        logging.info("Procedure info agent...")
        try:
            procedure_name = state["request_details"].get("procedure_name", "Unknown Procedure")
            tool_call = AIMessage(content="", tool_calls=[{"name": "or_rag_tools", "args": {"prompt": f"Tampilkan SOP/kebutuhan prosedur untuk {procedure_name}"}}])
            return {"messages": [tool_call]}
        except Exception as e:
            logging.error(f"Error getting procedure info: {e}")
            return {"error": f"Error getting procedure info: {e}"}
    
    def resource_check_agent(state: ORSchedulerAgentService):
        """
        Agen paling kompleks: menggunakan LLM untuk membuat *beberapa* kueri SQL 
        guna memeriksa ketersediaan dokter, staf, dan ruangan.
        """
        logging.info("Resource check agent...")

        # prompt instruction
        analysis_prompt = f"""
        Tugas Anda adalah menemukan jadwal operasi.
        Permintaan: {state['request_details']}
        Kebutuhan: {state['procedure_requirements']}
        
        Buatlah rencana dan kueri SQL yang diperlukan untuk menemukan slot yang tumpang tindih
        untuk semua sumber daya ini.
        
        Contoh Rencana:
        1.  Cari jadwal ahli bedah.
        2.  Cari jadwal ruang operasi yang sesuai.
        3.  Cari jadwal staf anestesi.
        4.  ...
        
        Mulai dengan membuat kueri pertama.
        """

        query = "SELECT 'placeholder_query_untuk_semua_sumber_daya'"
        tool_call = AIMessage(content="", tool_calls=[{"name": "sql_database_tool", "args": {"query": query}}])
        return {"messages": [tool_call]}
    
    def conflict_resolution_agent(state: ORSchedulerAgentService):
        """Jika tidak ada slot, agen ini mencoba mencari solusi (misal: memindahkan jadwal lain)."""
        logging.info("Conflict resolution agent...")
        return {"messages": AIMessage(content="Tidak ada slot yang tersedia.")}
    
    def notification_agent(state: ORSchedulerAgentService):
        """Konfirmasi jadwal dan update DB / Google Sheets."""
        logging.info("Notification agent...")
        final_schedule = state["final_schedule"]
        try:
            tool_call_gsheet = AIMessage(
                content="",
                tool_calls = {
                    "name": "google_sheets_append_tool",
                    "args": {"sheet_name": "Dashboard Master OR", "data_row": [final_schedule["request_id"], final_schedule["patient"], final_schedule["slot"]]}
                }
            )
            return {"messages": [tool_call_gsheet, AIMessage(content="Jadwal berhasil dikonfirmasi dan dicatat di Google Sheet.")]}
        except Exception as e:
            logging.error(f"Error appending to Google Sheet: {e}")
            return {"error": f"Error appending to Google Sheet: {e}"}
    
    def after_or_intake(state: ORSchedulerAgentService):
        logging.info("After OR intake...")
        sql_result_str = state["messages"][-1].content
        try:
            state["request_details"] = {"procedure_name": "Bedah Jantung Koroner (CABG)"}
            return "get_procedure_info"
        except Exception as e:
            logging.error(f"Error getting procedure info: {e}")
            return {"error": f"Error getting procedure info: {e}"}
    
    def after_procedure_info(state: ORSchedulerAgentService):
        logging.info("After procedure info...")
        return "check_resources"
    
    def after_resource_check(state: ORSchedulerAgentService):
        logging.info("After resource check...")
        slot_found = True

        if slot_found:
            state["final_schedule"] = {"request_id": 1, "patient": "Test", "slot": "Besok"} 
            return "notify_schedule"
        else:
            return "resolve_conflict"
    
    # alur workflow graph agent
    workflow = StateGraph(ORSchedulerAgentService)
    
    workflow.add_node("request_intake", request_intake_agent)
    workflow.add_node("call_tools", call_or_tools)
    workflow.add_node("get_procedure_info", procedure_info_agent)
    workflow.add_node("check_resources", resource_check_agent)
    workflow.add_node("resolve_conflict", conflict_resolution_agent)
    workflow.add_node("notify_schedule", notification_agent)

    workflow.set_entry_point("request_intake")

    workflow.add_edge("request_intake", "call_tools")
    workflow.add_conditional_edges("call_tools", lambda s: "get_procedure_info")

    workflow.add_edge("get_procedure_info", "call_tools")
    workflow.add_conditional_edges("call_tools", lambda s: "check_resources")

    workflow.add_edge("check_resources", "call_tools")
    workflow.add_conditional_edges(
        "call_tools", 
        after_resource_check, 
        {"notify_schedule": "notify_schedule", "resolve_conflict": "resolve_conflict"}
    )

    workflow.add_edge("resolve_conflict", END)
    workflow.add_edge("notify_schedule", "call_tools")
    workflow.add_conditional_edges("call_tools", lambda s: END)

    return workflow.compile()
        
    








