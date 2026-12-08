import os
import glob
import streamlit as st
from agents import generate_execution_plan, build_execution_graph

st.set_page_config(page_title="TactiScout AI — Multi-Agent Football Analyst", layout="wide")

st.title("TactiScout AI: Sistem Multi-Agent Analisis Taktis Sepak Bola")
st.caption("Arsitektur: Sense–Think–Act | Planning | Tool Use (TheStatsAPI + Cache) | Multi-Agent | Reflection | Human-in-the-Loop")

# Inisialisasi Session State
if "plan" not in st.session_state:
    st.session_state.plan = None
if "result" not in st.session_state:
    st.session_state.result = None

# Sidebar: Status API & Cache Manager
with st.sidebar:
    st.header("Status Sistem & Kuota")
    gemini_ok = bool(os.getenv("GOOGLE_API_KEY"))
    stats_ok = bool(os.getenv("THESTATSAPI_KEY"))
    st.write(f"Gemini API Key: {'Aktif' if gemini_ok else 'Belum diisi'}")
    st.write(f"TheStatsAPI Key: {'Aktif' if stats_ok else 'Belum diisi'}")

    cache_files = glob.glob("statsapi_cache/*.json")
    st.metric("File Tersimpan di Cache Lokal", f"{len(cache_files)} file")

    if st.button("Reset Sesi Analisis"):
        st.session_state.plan = None
        st.session_state.result = None
        st.rerun()

# Step 1: Human sebagai Goal Setter
st.subheader("1. Penentuan Tujuan Analisis (Goal Setter)")
default_goal = (
    "Cari pertandingan Final Piala Dunia 2026 di TheStatsAPI, lalu buat evaluasi taktis lengkap "
    "mencakup perbandingan statistik & efisiensi xG kedua tim, kronologi momen kunci dari menit 1 hingga akhir, "
    "serta pemain dengan performa terbaik."
)
user_goal = st.text_area("Masukkan Goal / Instruksi Tingkat Tinggi:", value=default_goal, height=100)

if st.button("Susun Rencana Eksekusi (Planner Agent)", type="primary"):
    with st.spinner("Planner Agent sedang menyusun dekomposisi tugas..."):
        st.session_state.plan = generate_execution_plan(user_goal)
        st.session_state.result = None

# Step 2: Human-in-the-Loop Gate (Persetujuan Rencana)
if st.session_state.plan:
    st.divider()
    st.subheader("2. Gerbang Persetujuan Manusia (Human-in-the-Loop Gate)")
    st.info(st.session_state.plan)

    col1, col2 = st.columns([1, 4])
    with col1:
        approve_btn = st.button("Setujui & Jalankan Agen", type="primary")
    with col2:
        cancel_btn = st.button("Batalkan Rencana")

    if cancel_btn:
        st.session_state.plan = None
        st.session_state.result = None
        st.rerun()

    if approve_btn:
        graph = build_execution_graph()
        with st.status("Menjalankan Siklus Otonom Multi-Agent...", expanded=True) as status:
            st.write("Menjalankan **Data Scout Agent** (Tool Use & Local Caching)...")
            final_state = graph.invoke(
                {
                    "user_goal": user_goal,
                    "execution_plan": st.session_state.plan,
                    "tool_logs": [],
                    "raw_data": "",
                    "draft_report": "",
                    "critique_feedback": "",
                    "revision_count": 0,
                    "is_approved": False,
                }
            )
            st.session_state.result = final_state
            status.update(label="Eksekusi Multi-Agent Selesai & Terverifikasi!", state="complete")

# Step 3: Output & Log Transparansi Agen
if st.session_state.result:
    res = st.session_state.result
    st.divider()
    st.subheader("3. Laporan Analisis Taktis Terverifikasi")
    st.markdown(res["draft_report"])

    st.download_button(
        label="Unduh Laporan (.md)",
        data=res["draft_report"],
        file_name="laporan_analisis_taktis.md",
        mime="text/markdown",
    )

    with st.expander("Lihat Log Eksekusi Multi-Agent (Bukti Tool Use & Reflection)"):
        st.markdown("**Jejak Pemanggilan Tool oleh Data Scout Agent:**")
        for log in res.get("tool_logs", []):
            st.code(log, language="text")

        st.markdown(f"**Jumlah Iterasi Analyst Agent:** `{res.get('revision_count', 1)}`")
        st.markdown("**Hasil Audit Critic Agent (Reflection Pattern):**")
        st.warning(res.get("critique_feedback", "-"))