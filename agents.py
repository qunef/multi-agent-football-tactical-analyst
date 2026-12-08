import os
from typing import TypedDict, List
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, END
from tools import ALL_TOOLS

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.2,
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)
llm_with_tools = llm.bind_tools(ALL_TOOLS)
tools_by_name = {t.name: t for t in ALL_TOOLS}

def _extract_text(content) -> str:
    """Mengonversi response.content (str atau list blok konten) menjadi string bersih."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return str(content)

class AgentState(TypedDict):
    user_goal: str
    execution_plan: str
    tool_logs: List[str]
    raw_data: str
    draft_report: str
    critique_feedback: str
    revision_count: int
    is_approved: bool


# ==============================================================================
# TAHAP 1: PLANNER AGENT (Planning Pattern sebelum Human-in-the-Loop Gate)
# ==============================================================================
def generate_execution_plan(user_goal: str) -> str:
    """Menyusun rencana langkah kerja yang akan ditinjau dan disetujui oleh manusia."""
    prompt = f"""
    Anda adalah Planner Agent dalam sistem analisis taktis sepak bola.
    Berdasarkan GOAL PENGGUNA berikut, susun rencana eksekusi teknis yang ringkas dan terstruktur:
    1. Daftar tahapan pengambilan data dan endpoint/tool yang akan dipanggil (pilih dari: search_competitions, get_competition_seasons, list_matches, get_match_stats, get_match_timeline, get_match_player_stats).
    2. Fokus metrik taktis yang akan dianalisis (misal: selisih Goals vs xG, momentum pergantian pemain, performa pemain kunci).
    3. Estimasi jumlah pemanggilan API (sebutkan bahwa cache lokal akan diprioritaskan).

    GOAL PENGGUNA:
    {user_goal}
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    return _extract_text(response.content)


# ==============================================================================
# AGENT 1: DATA SCOUT AGENT (Autonomous Tool Use)
# ==============================================================================
def scout_agent_node(state: AgentState):
    messages = [
        SystemMessage(
            content=(
                "Anda adalah Data Scout Agent. Tugas Anda mengumpulkan seluruh fakta pertandingan "
                "secara akurat menggunakan tools yang tersedia sesuai rencana dan goal pengguna. "
                "Jika pengguna belum memberikan match_id, cari dulu melalui search_competitions -> "
                "get_competition_seasons -> list_matches, lalu ambil stats, timeline, dan player_stats "
                "untuk pertandingan target. Berhentilah memanggil tool jika data sudah cukup."
            )
        ),
        HumanMessage(
            content=(
                f"GOAL PENGGUNA:\n{state['user_goal']}\n\n"
                f"RENCANA YANG DISETUJUI MANUSIA:\n{state['execution_plan']}"
            )
        ),
    ]

    logs = []
    collected_facts = []

    # Maksimal 7 putaran otonom pemanggilan tool
    for step in range(7):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            t_name = tc["name"]
            t_args = tc["args"]
            result_str = tools_by_name[t_name].invoke(t_args)

            source_tag = "CACHE" if '"LOCAL_CACHE"' in result_str else "API/OTHER"
            logs.append(f"[{source_tag}] {t_name}({t_args})")
            collected_facts.append(f"=== HASIL TOOL: {t_name} {t_args} ===\n{result_str}")

            messages.append(ToolMessage(content=str(result_str), tool_call_id=tc["id"]))

    return {
        "tool_logs": logs,
        "raw_data": "\n\n".join(collected_facts),
    }


# ==============================================================================
# AGENT 2: TACTICAL ANALYST AGENT (Synthesis & Tactical Reasoning)
# ==============================================================================
def analyst_agent_node(state: AgentState):
    rev = state.get("revision_count", 0)
    revision_instruction = ""

    if state.get("critique_feedback") and not state.get("is_approved", False):
        revision_instruction = (
            f"\n\nPERHATIAN — LAKUKAN REVISI BERDASARKAN HASIL REFLECTION CRITIC AGENT:\n"
            f"{state['critique_feedback']}\n\n"
            f"DRAF SEBELUMNYA YANG HARUS DIPERBAIKI:\n{state['draft_report']}"
        )

    prompt = f"""
    Anda adalah Tactical Football Analyst profesional.
    Susun laporan evaluasi taktis pertandingan dalam Bahasa Indonesia berdasarkan DATA MENTAH TERVERIFIKASI di bawah ini.

    Struktur laporan wajib mencakup:
    1. Ringkasan Pertandingan & Skor Akhir
    2. Analisis Statistik & Efisiensi Serangan (Penguasaan bola, tembakan, perbandingan xG vs Gol aktual)
    3. Kronologi Momen Kunci & Dampak Pergantian Pemain (dari menit awal hingga akhir)
    4. Sorotan Performa Pemain Terbaik (Key Performers)
    5. Kesimpulan Taktis

    Aturan ketat: Gunakan HANYA angka dan fakta yang ada pada DATA MENTAH. Jangan mengarang statistik.

    GOAL PENGGUNA:
    {state['user_goal']}

    DATA MENTAH DARI THESTATSAPI:
    {state['raw_data']}
    {revision_instruction}
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    return {
        "draft_report": _extract_text(response.content),
        "revision_count": rev + 1,
    }


# ==============================================================================
# AGENT 3: CRITIC / VERIFIER AGENT (Reflection Pattern)
# ==============================================================================
def critic_agent_node(state: AgentState):
    prompt = f"""
    Anda adalah Critic Agent yang menjalankan pola REFLECTION (audit akurasi & kelengkapan).
    Bandingkan DRAF LAPORAN dengan DATA MENTAH API di bawah ini secara teliti:
    1. Apakah skor, nilai xG, jumlah tembakan, penguasaan bola, dan menit gol/kartu/pergantian di draf sesuai 100% dengan DATA MENTAH?
    2. Apakah seluruh bagian dari GOAL PENGGUNA sudah terjawab tuntas?

    Format respons wajib:
    - Jika sudah akurat dan lengkap, tulis kata pertama persis: APPROVED
      lalu sertakan ringkasan validasi singkat.
    - Jika ada angka keliru, halusinasi, atau bagian analisis yang terlewat, tulis kata pertama persis: REVISE
      lalu sebutkan poin koreksi secara spesifik.

    DATA MENTAH API:
    {state['raw_data']}

    DRAF LAPORAN:
    {state['draft_report']}
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    verdict = _extract_text(response.content).strip()

    # Lolos jika disetujui Critic atau sudah mencapai batas maksimal 2x revisi
    approved = verdict.upper().startswith("APPROVED") or state.get("revision_count", 1) >= 2

    return {
        "critique_feedback": verdict,
        "is_approved": approved,
    }


def route_after_critic(state: AgentState):
    return END if state["is_approved"] else "analyst"


def build_execution_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("scout", scout_agent_node)
    workflow.add_node("analyst", analyst_agent_node)
    workflow.add_node("critic", critic_agent_node)

    workflow.set_entry_point("scout")
    workflow.add_edge("scout", "analyst")
    workflow.add_edge("analyst", "critic")
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {END: END, "analyst": "analyst"},
    )
    return workflow.compile()