import streamlit as st
import os
import tempfile
import time
from rag_app import App

# ==========================================
# 1. PAGE CONFIG & CUSTOM CSS (Premium Industrial)
# ==========================================
st.set_page_config(
    page_title="Unified Operations Brain | CRAG",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        /* Sleek Industrial Dark Theme Overrides */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono:wght@400;700&display=swap');
        
        .stApp { 
            font-family: 'Inter', sans-serif; 
            background-color: #090B10;
        }
        
        /* Headers */
        h1, h2, h3 { color: #F8FAFC; font-weight: 600; letter-spacing: -0.02em; }
        
        /* Custom Dashboard Cards (Glassmorphism) */
        .telemetry-card {
            background: rgba(30, 41, 59, 0.6);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            padding: 24px;
            border-radius: 12px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            color: #CBD5E1;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .telemetry-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4);
            border: 1px solid rgba(255, 255, 255, 0.15);
        }
        .telemetry-value { 
            font-size: 36px; 
            font-weight: 700; 
            background: linear-gradient(135deg, #4ADE80 0%, #10B981 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-top: 8px;
            font-family: 'JetBrains Mono', monospace;
        }
        .telemetry-value.warning { background: linear-gradient(135deg, #FACC15 0%, #EAB308 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .telemetry-value.danger { background: linear-gradient(135deg, #F87171 0%, #EF4444 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .telemetry-label { font-size: 13px; text-transform: uppercase; letter-spacing: 1.5px; color: #94A3B8; font-weight: 600; display: flex; align-items: center; gap: 8px;}
        
        /* Terminal Status Text */
        .terminal-status {
            font-family: 'JetBrains Mono', monospace;
            color: #38BDF8;
            background: #0F172A;
            padding: 12px;
            border-radius: 6px;
            border-left: 3px solid #38BDF8;
            font-size: 13px;
        }

        /* Status Badges */
        .badge-organic { background: rgba(16, 185, 129, 0.1); color: #10B981; padding: 6px 12px; border-radius: 6px; border: 1px solid rgba(16, 185, 129, 0.2); font-size: 12px; font-weight: 600; display: inline-block; }
        .badge-cheat { background: rgba(239, 68, 68, 0.1); color: #EF4444; padding: 6px 12px; border-radius: 6px; border: 1px solid rgba(239, 68, 68, 0.2); font-size: 12px; font-weight: 600; display: inline-block; }
        
        /* Message Boxes */
        .anti-cheat-box {
            background-color: rgba(239, 68, 68, 0.1);
            border-left: 4px solid #EF4444;
            padding: 12px 16px;
            border-radius: 4px;
            margin: 10px 0;
            font-size: 0.9em;
            color: #FCA5A5;
        }
        .constraint-box {
            background-color: rgba(51, 65, 85, 0.5);
            padding: 12px;
            border-radius: 6px;
            border-left: 3px solid #60A5FA;
            margin-bottom: 15px;
            font-size: 0.85em;
            color: #E2E8F0;
        }
        .error-box { color: #FCA5A5; font-size: 0.85em; padding: 5px 0; }

        /* Clean up the chat input */
        .stChatInputContainer { padding-bottom: 20px; }
        
        /* Expander UI */
        .streamlit-expanderHeader {
            background-color: rgba(30, 41, 59, 0.4) !important;
            border-radius: 8px !important;
            border: 1px solid rgba(255,255,255,0.05) !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. STATE INITIALIZATION
# ==========================================
if "app" not in st.session_state:
    st.session_state.app = App()
if "messages" not in st.session_state:
    st.session_state.messages = []

db_exists = os.path.exists("./chroma_db")
if "ingested" not in st.session_state:
    st.session_state.ingested = db_exists
if "ingestion_in_progress" not in st.session_state:
    st.session_state.ingestion_in_progress = False

# ==========================================
# 3. SIDEBAR: DATA CONTROL CENTER
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2823/2823545.png", width=60)
    st.title("Control Center")
    st.caption("Industrial Knowledge Graph & Vector DB")

    st.divider()

    # --- LOAD EXISTING DB BUTTON ---
    st.subheader("🔌 Connection")
    if st.button("Load Existing Database", use_container_width=True, type="secondary"):
        with st.spinner("Connecting to ChromaDB & Neo4j..."):
            success = st.session_state.app.load_existing_databases()
            if success:
                st.session_state.ingested = True
                st.success("✅ Connected to existing databases!")
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": "🔌 **System Connected.** I am synced to your existing Knowledge Graph and Vector Store. How can I assist you with the plant operations today?",
                    }
                )
                st.rerun()
            else:
                st.error("❌ Failed to connect. Check terminal logs.")

    st.divider()

    # --- INGESTION CONTROLS ---
    st.subheader("📥 Ingest New Data")

    st.markdown(
        '<div class="constraint-box"><b>Limits:</b> Max 20 Uploads | 10MB per file<br><b>Formats:</b> PDF, TXT, JSON, MD, CSV, URL</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**1. Local Folder (Simulated DB)**")
    folder_path = st.text_input(
        "Folder Path",
        label_visibility="collapsed",
        placeholder="industrial_intelligence_platform",
        disabled=st.session_state.ingestion_in_progress,
    )

    st.markdown("**2. Upload Documents**")
    uploaded_files = st.file_uploader(
        "Upload",
        label_visibility="collapsed",
        type=["pdf", "txt", "json", "md", "docx", "csv"],
        accept_multiple_files=True,
        disabled=st.session_state.ingestion_in_progress,
    )

    st.markdown("**3. Web URL**")
    web_url = st.text_input(
        "URL",
        label_visibility="collapsed",
        placeholder="https://example.com/report",
        disabled=st.session_state.ingestion_in_progress,
    )

    if st.button("🚀 Run Hybrid Ingestion", type="primary", use_container_width=True):
        st.session_state.ingestion_in_progress = True
        file_paths = []
        urls = []
        anti_cheat_triggered = False
        file_errors = []

        with st.spinner("Initializing Dual-Engine Ingestion..."):
            temp_dir = tempfile.mkdtemp()

            if web_url and web_url.strip():
                clean_url = web_url.strip().lower()
                if clean_url.startswith("http://") or clean_url.startswith("https://"):
                    urls.append(web_url.strip())
                else:
                    file_errors.append("❌ URL must start with http:// or https://")

            if uploaded_files:
                if len(uploaded_files) > 20:
                    file_errors.append(
                        f"❌ Too many files: {len(uploaded_files)}/20 max"
                    )
                else:
                    for file in uploaded_files:
                        file_size_mb = file.size / (1024 * 1024)
                        if file_size_mb > 10:
                            file_errors.append(
                                f"❌ '{file.name}' is {file_size_mb:.1f}MB (10MB max)"
                            )
                            continue

                        if file.name.lower() in [
                            "nodes.csv",
                            "edges.csv",
                            "plant_topology.graphml",
                        ]:
                            anti_cheat_triggered = True
                            st.markdown(
                                f'<div class="anti-cheat-box">🛡️ <b>Anti-Cheat:</b> Blocked `{file.name}`.</div>',
                                unsafe_allow_html=True,
                            )
                            continue

                        file_path = os.path.join(temp_dir, file.name)
                        with open(file_path, "wb") as f:
                            f.write(file.getbuffer())
                        file_paths.append(file_path)

            if folder_path and os.path.isdir(folder_path):
                for root, dirs, files in os.walk(folder_path):
                    for file in files:
                        if file.lower() in [
                            "nodes.csv",
                            "edges.csv",
                            "plant_topology.graphml",
                        ]:
                            if not anti_cheat_triggered:
                                st.markdown(
                                    f'<div class="anti-cheat-box">🛡️ <b>Anti-Cheat Active:</b> Blocked answer keys to force organic learning.</div>',
                                    unsafe_allow_html=True,
                                )
                            anti_cheat_triggered = True
                            continue

                        if file.lower().endswith(
                            (".pdf", ".txt", ".md", ".json", ".docx", ".csv")
                        ):
                            file_paths.append(os.path.join(root, file))

            if file_errors:
                for err in file_errors:
                    st.markdown(
                        f'<div class="error-box">{err}</div>', unsafe_allow_html=True
                    )
            elif file_paths or urls:
                try:
                    st.session_state.app.ingest(pdf_file_paths=file_paths, urls=urls)
                    st.session_state.ingested = True
                    st.success(
                        f"✅ Ingested {len(file_paths)} files and {len(urls)} URLs!"
                    )
                    if anti_cheat_triggered:
                        st.toast(
                            "🛡️ Graph mapped autonomously without structural answer keys!",
                            icon="🧠",
                        )
                except Exception as e:
                    st.error(f"❌ Ingestion failed: {str(e)}")
            else:
                st.warning("⚠️ No valid files or URLs found.")

        st.session_state.ingestion_in_progress = False

    st.divider()

    st.subheader("⚙️ System Status")
    if st.session_state.ingested:
        st.markdown(
            "<span class='badge-organic'>🟢 ONLINE: Dual-Engine Active</span>",
            unsafe_allow_html=True,
        )
        st.caption("Vector DB: Chroma | Graph DB: Neo4j")
    else:
        st.markdown(
            "<span class='badge-cheat'>🔴 OFFLINE: Awaiting Data</span>",
            unsafe_allow_html=True,
        )

    st.write("")
    if st.button("🗑️ Clear Database Memory", use_container_width=True):
        st.session_state.app.clear()
        st.session_state.ingested = False
        st.session_state.messages = []
        st.rerun()

# ==========================================
# 4. MAIN AREA: INTELLIGENCE TERMINAL
# ==========================================
st.title("🏭 Unified Operations Brain")
st.markdown(
    "Query deep operational links across **Shift Handovers**, **Work Orders**, **Supply Chain**, and **SCADA History**."
)
st.write("")  # Spacer

# Display Chat History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input
if prompt := st.chat_input(
    "E.g., Explain the sequence of events that led to the failure of PMP-108..."
):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if not st.session_state.ingested:
        st.error(
            "⚠️ **System Offline:** The Operations Brain is empty. Please Load Existing Database or Ingest Data via the Control Center."
        )
    else:
        with st.chat_message("assistant"):
            # Live Status Terminal
            status_placeholder = st.empty()
            with status_placeholder.container():
                st.markdown(
                    "<div class='terminal-status'>[SYSTEM] Initiating multi-agent reasoning protocol...</div>",
                    unsafe_allow_html=True,
                )

            metrics_container = st.empty()
            answer_container = st.empty()
            logs_expander = st.expander(
                "🔍 View AI Reasoning & Retrieved Evidence", expanded=False
            )

            final_generation = ""
            system_confidence = "Evaluating..."
            metrics = {"context": 0.0, "faithfulness": 0.0, "relevancy": 0.0}
            reasoning = {"faith": "Pending...", "rel": "Pending..."}

            try:
                # Execute pipeline and stream updates
                results = st.session_state.app.invoke(prompt)

                for step in results:
                    for node_name, state in step.items():
                        # Update status UI dynamically
                        with status_placeholder.container():
                            st.markdown(
                                f"<div class='terminal-status'>[AGENT THREAD] Running module: <b>{node_name.upper()}</b>...</div>",
                                unsafe_allow_html=True,
                            )

                        if "context_precision_score" in state:
                            metrics["context"] = float(
                                state.get("context_precision_score", 0.0)
                            )
                        if "faithfulness_score" in state:
                            metrics["faithfulness"] = float(
                                state.get("faithfulness_score", 0.0)
                            )
                            reasoning["faith"] = state.get(
                                "faithfulness_reasoning", "N/A"
                            )
                        if "answer_relevance_score" in state:
                            metrics["relevancy"] = float(
                                state.get("answer_relevance_score", 0.0)
                            )
                            reasoning["rel"] = state.get(
                                "answer_relevance_reasoning", "N/A"
                            )
                        if "system_confidence" in state:
                            system_confidence = state["system_confidence"]

                        if "generation" in state and state["generation"]:
                            final_generation = state["generation"]

                        if node_name == "supervisor":
                            with logs_expander:
                                st.markdown(
                                    f"#### 🎯 System Calibration: `{system_confidence}`"
                                )

                                v_find = state.get("vector_findings", [])
                                if v_find:
                                    st.markdown("##### 📄 Vector Evidence")
                                    for i, v in enumerate(v_find):
                                        score_val = v.get("score", 0.0)
                                        score_str = (
                                            f"{score_val:.2f}"
                                            if isinstance(score_val, float)
                                            else str(score_val)
                                        )
                                        st.markdown(
                                            f"**{i+1}. {v.get('source')}** | Method: `{v.get('method')}` | Score: `{score_str}`\n```text\n{v.get('content')}\n```"
                                        )

                                g_find = state.get("graph_findings", [])
                                if g_find:
                                    st.markdown("##### 🕸️ Graph Evidence")
                                    for i, g in enumerate(g_find):
                                        score_val = g.get("score", 0.0)
                                        score_str = (
                                            f"{score_val:.2f}"
                                            if isinstance(score_val, float)
                                            else str(score_val)
                                        )
                                        st.markdown(
                                            f"**{i+1}. {g.get('source')}** | Method: `{g.get('method')}` | Score: `{score_str}`\n```text\n{g.get('content')}\n```"
                                        )

                # Clear live status once done
                status_placeholder.empty()

                # --- RENDER TELEMETRY DASHBOARD ---
                with metrics_container.container():
                    st.markdown("### 📊 Ragas Telemetry")
                    m1, m2, m3 = st.columns(3)

                    # Logic for color coding metrics
                    def get_metric_class(val):
                        if val >= 80:
                            return ""
                        elif val >= 50:
                            return "warning"
                        return "danger"

                    with m1:
                        st.markdown(
                            f"""<div class="telemetry-card">
                                <div class="telemetry-label">🎯 Context Precision</div>
                                <div class="telemetry-value {get_metric_class(metrics["context"])}">{metrics["context"]:.1f}%</div>
                                </div>""",
                            unsafe_allow_html=True,
                        )
                    with m2:
                        st.markdown(
                            f"""<div class="telemetry-card">
                                <div class="telemetry-label">🛡️ Faithfulness (Grounded)</div>
                                <div class="telemetry-value {get_metric_class(metrics["faithfulness"])}">{metrics["faithfulness"]:.1f}%</div>
                                </div>""",
                            unsafe_allow_html=True,
                        )
                    with m3:
                        st.markdown(
                            f"""<div class="telemetry-card">
                                <div class="telemetry-label">✨ Answer Relevancy</div>
                                <div class="telemetry-value {get_metric_class(metrics["relevancy"])}">{metrics["relevancy"]:.1f}%</div>
                                </div>""",
                            unsafe_allow_html=True,
                        )
                    st.write("")

                # --- RENDER REASONING ---
                with logs_expander:
                    st.markdown("#### ⚖️ Supervisor Judgments")
                    st.info(f"**Faithfulness Analysis:** {reasoning.get('faith')}")
                    st.info(f"**Relevancy Analysis:** {reasoning.get('rel')}")

                # --- RENDER FINAL ANSWER ---
                if final_generation:
                    # ==========================================
                    # CLEAN COPILOT CITATION FEATURE
                    # Extracts clean, readable source file names
                    # ==========================================
                    citations = []
                    for doc in state.get("documents", []):
                        if hasattr(doc, "metadata"):
                            meta = doc.metadata or {}
                            # Prefer source_file, source, or document_section over internal hashes
                            source = (
                                meta.get("source_file")
                                or meta.get("source")
                                or meta.get("document_id")
                            )
                            if source:
                                # Clean path to get just the filename if it's a full path
                                source_name = os.path.basename(str(source))
                                if source_name and source_name not in citations:
                                    citations.append(source_name)

                    if citations:
                        source_badges = "`, `".join(
                            citations[:4]
                        )  # Show up to 4 clean sources
                        if len(citations) > 4:
                            source_badges += f"`, and {len(citations) - 4} more"

                        final_generation += (
                            f"\n\n---\n**📚 Sources:** `{source_badges}`"
                        )

                    answer_container.success(final_generation)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": final_generation}
                    )
                else:
                    if metrics["context"] == 0.0:
                        answer_container.error(
                            "❌ **Context Failure:** No relevant operational data was found in the Vector or Graph databases."
                        )
                    elif metrics["faithfulness"] == 0.0:
                        answer_container.warning(
                            "⚠️ **Hallucination Blocked:** The agent attempted to generate an answer not supported by the operational evidence."
                        )
                    else:
                        answer_container.warning(
                            "⚠️ No valid answer could be generated."
                        )

            except Exception as e:
                st.error(f"❌ Pipeline crashed: {str(e)}")
