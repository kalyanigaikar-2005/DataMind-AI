# ============================================================
# DATAMIND AI - STREAMLIT APPLICATION
# ============================================================

import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd

from src.dataset_handler import (
    load_uploaded_dataset,
    analyze_uploaded_dataset,
)
from src.rag_handler import (
    initialize_rag_system,
    process_uploaded_documents,
    clear_uploaded_documents,
)
from src.query_router import execute_query
from src.llm_engine import initialize_gemini


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="DataMind AI | Analytics Copilot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SESSION STATE AND RAG SESSION
# ============================================================

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex

DEFAULT_STATE = {
    "uploaded_datasets": {},
    "uploaded_documents": {},
    "document_upload_ids": {},
    "messages": [],
    "suggested_questions": [],
    "app_version": "2.1",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value.copy() if isinstance(value, (dict, list)) else value

# Remove obsolete placeholder replies left by the previous app version.
if st.session_state.get("_chat_version") != "2.1":
    st.session_state.messages = []
    st.session_state.suggested_questions = []
    st.session_state["_chat_version"] = "2.1"

initialize_rag_system(session_id=st.session_state.session_id)


# ============================================================
# PROFESSIONAL UI THEME
# ============================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ============================================================
   GLOBAL THEME
============================================================ */

:root {
    --ink: #172033;
    --muted: #64748b;
    --blue: #2563eb;
    --blue-dark: #1d4ed8;
    --line: #e2e8f0;
    --surface: #ffffff;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f5f7fb;
    color: var(--ink);
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* ============================================================
   SIDEBAR
============================================================ */

section[data-testid="stSidebar"] {
    background: #111827 !important;
    border-right: 1px solid #263247 !important;
}

/* Sidebar general text */
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown span,
section[data-testid="stSidebar"] .stMarkdown strong,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #E2E8F0 !important;
    -webkit-text-fill-color: #E2E8F0 !important;
    opacity: 1 !important;
}

/* Brand */
.brand {
    color: #FFFFFF !important;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: -0.8px;
    padding: 10px 0 2px;
}

.brand span {
    color: #60A5FA !important;
}

.sidebar-caption {
    color: #94A3B8 !important;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 1.25px;
    margin: 0 0 22px;
}

/* Workspace Summary heading */
section[data-testid="stSidebar"] .workspace-summary {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    letter-spacing: 0.4px;
    opacity: 1 !important;
}

/* Workspace Summary counts */
section[data-testid="stSidebar"] .workspace-count {
    color: #E2E8F0 !important;
    -webkit-text-fill-color: #E2E8F0 !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    opacity: 1 !important;
    margin: 8px 0;
}

/* Navigation */
section[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent;
    border-radius: 9px;
    padding: 7px 9px;
    color: #F1F5F9 !important;
}

section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #1E293B !important;
}

/* Sidebar separators */
section[data-testid="stSidebar"] hr {
    border-color: #475569 !important;
    opacity: 0.8;
}

/* ============================================================
   FILE UPLOADER
============================================================ */

section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 10px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: #FFFFFF !important;
    border: 1px dashed #94A3B8 !important;
    border-radius: 9px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] p,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] span {
    color: #1E293B !important;
    -webkit-text-fill-color: #1E293B !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] svg {
    color: #475569 !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #2563EB !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* ============================================================
   MAIN TITLES AND CARDS
============================================================ */

.main-title {
    color: #172033;
    font-size: 34px;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -1px;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 14px;
    margin-bottom: 24px;
}

.hero {
    background: linear-gradient(
        120deg,
        #172554 0%,
        #1D4ED8 58%,
        #4338CA 100%
    );
    border-radius: 18px;
    padding: 30px 32px;
    margin: 12px 0 24px;
    box-shadow: 0 12px 30px rgba(30, 64, 175, .13);
}

.hero h2 {
    color: #FFFFFF !important;
    font-size: 26px;
    margin-bottom: 8px;
}

.hero p {
    color: #DBEAFE !important;
    font-size: 14px;
    margin-bottom: 0;
}

.feature-card {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 14px;
    padding: 20px;
    min-height: 155px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, .035);
}

.feature-icon {
    font-size: 26px;
    margin-bottom: 10px;
}

.feature-title {
    color: #172033;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 7px;
}

.feature-desc {
    color: #64748B;
    font-size: 13px;
    line-height: 1.6;
}

.section-title {
    color: #172033;
    font-size: 20px;
    font-weight: 700;
    margin: 25px 0 14px;
}

/* ============================================================
   METRICS, DATAFRAMES AND CHAT
============================================================ */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 12px;
    padding: 13px 16px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
}

div[data-testid="stChatMessage"] {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 13px;
    padding: 14px 16px;
    margin-bottom: 10px;
}

/* ============================================================
   BUTTONS
============================================================ */

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 40px;
}

/* Clear uploaded files - red button */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #B91C1C !important;
    border: 1px solid #B91C1C !important;
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}

/* Secondary sidebar buttons */
section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: #1E293B !important;
    border: 1px solid #475569 !important;
    color: #F8FAFC !important;
}

section[data-testid="stSidebar"] .stButton > button[kind="secondary"] p {
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
}

/* Application status */
.status-pill {
    display: inline-block;
    color: #BBF7D0 !important;
    background: #14532D;
    border: 1px solid #166534;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
}

/* ============================================================
   INPUTS
============================================================ */

.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    border-radius: 9px !important;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

</style>
""",
    unsafe_allow_html=True,
)



# ============================================================
# CONTEXT-AWARE FOLLOW-UP QUESTION GENERATION
# ============================================================

def generate_follow_up_questions(last_query="", last_answer=""):
    """Ask Gemini for useful follow-ups based on current files and chat."""
    dataset_context = []
    for name, info in st.session_state.uploaded_datasets.items():
        df = info.get("data")
        if df is not None:
            dataset_context.append(
                f"Dataset: {name}; rows: {len(df)}; columns: {', '.join(map(str, df.columns[:30]))}"
            )

    document_context = []
    for name, info in st.session_state.uploaded_documents.items():
        snippet = str(info.get("text", ""))[:700].replace("\\n", " ")
        document_context.append(f"Document: {name}; extracted text preview: {snippet}")

    history = st.session_state.messages[-6:]
    history_text = "\\n".join(
        f"{item['role']}: {item['content'][:500]}" for item in history
    )

    prompt = f"""
You are generating follow-up question suggestions for DataMind AI.
Generate exactly 3 short, useful questions that the user could ask next.
Use the current conversation and uploaded file context when relevant.
If no files are uploaded, suggest natural follow-up questions about the topic.
Do not suggest questions that require files that are not uploaded.
Do not repeat the user's question.
Return only the 3 questions, one per line, without numbering or explanation.

Uploaded datasets:
{chr(10).join(dataset_context) if dataset_context else "None"}

Uploaded documents:
{chr(10).join(document_context) if document_context else "None"}

Recent conversation:
{history_text}

Latest user question:
{last_query}

Latest assistant answer:
{last_answer[:1800]}
"""
    try:
        llm = initialize_gemini()
        response = llm.invoke(prompt)
        raw = getattr(response, "text", None) or str(response)
        questions = [
            line.strip().lstrip("-•0123456789. ").strip()
            for line in raw.splitlines()
            if line.strip()
        ]
        return [q for q in questions if q][:3]
    except Exception:
        # Keep the app usable if suggestion generation is temporarily unavailable.
        if st.session_state.uploaded_datasets or st.session_state.uploaded_documents:
            return [
                "Can you explain the key insight in more detail?",
                "What else should I investigate in these files?",
                "Can you provide a concise summary of the findings?",
            ]
        return [
            "Can you give me a practical example?",
            "What are the key concepts I should understand next?",
            "How can I apply this in a real-world situation?",
        ]


# ============================================================
# FILE PROCESSING
# ============================================================

def process_uploaded_files(files):
    """Load datasets with Pandas and index documents in the RAG store."""
    processed_any = False
    for uploaded_file in files:
        file_name = uploaded_file.name
        extension = file_name.lower().rsplit(".", 1)[-1]

        try:
            if extension in {"csv", "xlsx", "xls"}:
                if file_name in st.session_state.uploaded_datasets:
                    continue

                df = load_uploaded_dataset(uploaded_file)
                profile = analyze_uploaded_dataset(df)
                st.session_state.uploaded_datasets[file_name] = {
                    "data": df,
                    "profile": profile,
                }
                st.toast(f"Dataset loaded: {file_name}", icon="📊")
                processed_any = True

            elif extension in {"pdf", "docx", "txt"}:
                if file_name in st.session_state.uploaded_documents:
                    continue

                results = process_uploaded_documents(
                    [uploaded_file],
                    session_id=st.session_state.session_id,
                )
                if not results:
                    raise ValueError("The document processor returned no result.")

                document = results[0]
                st.session_state.uploaded_documents[file_name] = document
                st.session_state.document_upload_ids[file_name] = document["upload_id"]
                st.toast(f"Document indexed: {file_name}", icon="📄")
                processed_any = True

            else:
                st.warning(f"Unsupported file type: {file_name}")

        except Exception as error:
            st.error(f"Unable to process {file_name}: {error}")

    if processed_any:
        st.session_state.suggested_questions = generate_follow_up_questions(
            last_query="I have just uploaded these files. What useful questions can I ask?",
            last_answer="Suggest questions that help explore the uploaded files.",
        )


def clear_workspace_files():
    """Clear active documents from Chroma and remove uploaded file state."""
    clear_uploaded_documents(session_id=st.session_state.session_id)
    st.session_state.uploaded_datasets = {}
    st.session_state.uploaded_documents = {}
    st.session_state.document_upload_ids = {}
    st.session_state.messages = []
    st.session_state.suggested_questions = []
    # Change the key so the uploader resets after clearing.
    st.session_state.uploader_key = uuid.uuid4().hex


def show_metric_cards(profile):
    columns = st.columns(4)
    columns[0].metric("Total rows", f"{profile['rows']:,}")
    columns[1].metric("Total columns", profile["columns"])
    columns[2].metric("Duplicate rows", profile["duplicate_rows"])
    columns[3].metric("Missing values", sum(profile["missing_values"].values()))


def show_dataset_profile(profile):
    st.subheader("Column information")
    column_info = pd.DataFrame({
        "Column": list(profile["data_types"].keys()),
        "Data type": list(profile["data_types"].values()),
        "Missing values": list(profile["missing_values"].values()),
    })
    st.dataframe(column_info, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Numeric columns**")
        st.write(profile["numeric_columns"])
    with right:
        st.markdown("**Categorical columns**")
        st.write(profile["categorical_columns"])


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('<div class="brand">🤖 DataMind <span>AI</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-caption">YOUR INTELLIGENT DATA COPILOT</div>', unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        ["🏠 Overview", "💬 AI Assistant", "📊 Data Analytics", "📁 Documents"],
        label_visibility="visible",
    )

    st.divider()
    st.markdown("**UPLOAD YOUR FILES**")
    st.caption("CSV, Excel, PDF, Word or text files")

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = "main_uploader"

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["csv", "xlsx", "xls", "pdf", "docx", "txt"],
        accept_multiple_files=True,
        key=st.session_state.uploader_key,
        help="Upload datasets and documents to ask questions about them.",
    )
    if uploaded_files:
        process_uploaded_files(uploaded_files)

    st.divider()
    st.markdown("**WORKSPACE SUMMARY**")
    st.caption(f"📊 Datasets: {len(st.session_state.uploaded_datasets)}")
    st.caption(f"📄 Documents: {len(st.session_state.uploaded_documents)}")

    st.divider()
    if st.button("Clear uploaded files", type="primary", use_container_width=True):
        try:
            clear_workspace_files()
            st.success("Uploaded files and active document index cleared.")
            st.rerun()
        except Exception as error:
            st.error(f"Could not clear uploaded files: {error}")

    st.markdown('<span class="status-pill">● Application online</span>', unsafe_allow_html=True)
    st.markdown(" ")
    st.caption("DataMind AI · Portfolio project")
    st.caption("Python · Pandas · Streamlit · Gemini · RAG")


# ============================================================
# OVERVIEW PAGE
# ============================================================

if page == "🏠 Overview":
    st.markdown('<div class="main-title">Welcome to DataMind AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Your intelligent workspace for data analytics, document research and AI-powered insights.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="hero">
            <h2>Turn your data into meaningful insights.</h2>
            <p>Analyze datasets, understand documents and explore information with your AI-powered analytics copilot.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Explore your workspace</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    cards = [
        ("📊", "Data analytics", "Profile datasets, calculate statistics, inspect missing values and explore patterns."),
        ("📚", "Document intelligence", "Upload PDF, DOCX and TXT files and ask questions grounded in their content."),
        ("🧠", "AI assistant", "Ask general questions or combine insights from your uploaded datasets and documents."),
    ]
    for col, (icon, title, description) in zip((c1, c2, c3), cards):
        with col:
            st.markdown(
                f'<div class="feature-card"><div class="feature-icon">{icon}</div><div class="feature-title">{title}</div><div class="feature-desc">{description}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-title">Workspace summary</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Uploaded datasets", len(st.session_state.uploaded_datasets))
    m2.metric("Uploaded documents", len(st.session_state.uploaded_documents))
    m3.metric("Chat messages", len(st.session_state.messages))
    if not st.session_state.uploaded_datasets and not st.session_state.uploaded_documents:
        st.info("Upload a dataset or document from the sidebar to get started. You can also ask the AI Assistant general questions without uploading files.")


# ============================================================
# AI ASSISTANT PAGE
# ============================================================

elif page == "💬 AI Assistant":
    st.markdown('<div class="main-title">AI Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Ask questions about your files or explore general topics.</div>', unsafe_allow_html=True)

    a, b = st.columns(2)
    a.metric("Datasets available", len(st.session_state.uploaded_datasets))
    b.metric("Documents available", len(st.session_state.uploaded_documents))

    if len(st.session_state.uploaded_datasets) > 1:
        dataset_names = list(st.session_state.uploaded_datasets.keys())
        selected_dataset_name = st.selectbox(
            "Dataset to use for dataset questions",
            options=dataset_names,
            key="assistant_dataset_selection",
        )
    elif st.session_state.uploaded_datasets:
        selected_dataset_name = next(iter(st.session_state.uploaded_datasets))
    else:
        selected_dataset_name = None

    if st.session_state.suggested_questions:
        with st.container(border=True):
            st.markdown("**Suggested next questions**")
            for question in st.session_state.suggested_questions:
                st.markdown(f"- {question}")
    elif not st.session_state.uploaded_datasets and not st.session_state.uploaded_documents:
        st.caption("Ask any question to get started. Follow-up suggestions will appear after the answer.")



    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_query = st.chat_input("Ask DataMind AI a question...")
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your question..."):
                try:
                    answer = execute_query(
                        query=user_query,
                        datasets=st.session_state.uploaded_datasets,
                        session_id=st.session_state.session_id,
                        upload_ids=list(st.session_state.document_upload_ids.values()),
                        selected_dataset_name=selected_dataset_name,
                    )
                except Exception as error:
                    answer = f"I couldn't complete that request. Please try again.\n\nTechnical detail: {error}"
            st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.suggested_questions = generate_follow_up_questions(
            last_query=user_query,
            last_answer=answer,
        )
        st.rerun()


# ============================================================
# DATA ANALYTICS PAGE
# ============================================================

elif page == "📊 Data Analytics":
    st.markdown('<div class="main-title">Data Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Profile, inspect and explore your uploaded datasets.</div>', unsafe_allow_html=True)

    datasets = st.session_state.uploaded_datasets
    if not datasets:
        st.info("No dataset uploaded yet. Upload a CSV or Excel file using the sidebar.")
    else:
        selected_file = st.selectbox("Select dataset", list(datasets.keys()), key="analytics_dataset_selection")
        dataset_info = datasets[selected_file]
        df = dataset_info["data"]
        profile = dataset_info["profile"]

        st.markdown("### Dataset summary")
        show_metric_cards(profile)
        st.divider()

        st.subheader("Dataset preview")
        st.dataframe(df.head(25), use_container_width=True, hide_index=True)
        st.divider()

        show_dataset_profile(profile)
        st.divider()

        st.subheader("Statistical summary")
        if profile["numeric_columns"]:
            st.dataframe(df[profile["numeric_columns"]].describe().round(2), use_container_width=True)
        else:
            st.info("This dataset does not contain numeric columns.")
        st.divider()

        st.subheader("Missing value analysis")
        missing_df = pd.DataFrame({
            "Column": list(profile["missing_values"].keys()),
            "Missing values": list(profile["missing_values"].values()),
        })
        missing_df = missing_df[missing_df["Missing values"] > 0]
        if not missing_df.empty:
            st.dataframe(missing_df, use_container_width=True, hide_index=True)
        else:
            st.success("No missing values found in this dataset.")
        st.divider()

        st.subheader("Data visualization")
        numeric_columns = profile["numeric_columns"]
        if numeric_columns:
            selected_column = st.selectbox("Choose a numeric column", numeric_columns, key="visualization_column")
            st.bar_chart(df[selected_column].dropna().head(30))
        else:
            st.info("No numeric columns are available for visualization.")


# ============================================================
# DOCUMENTS PAGE
# ============================================================

elif page == "📁 Documents":
    st.markdown('<div class="main-title">Document Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Manage, inspect and review your uploaded documents.</div>', unsafe_allow_html=True)

    documents = st.session_state.uploaded_documents
    if not documents:
        st.info("No documents uploaded yet. Upload PDF, DOCX or TXT files using the sidebar.")
    else:
        selected_file = st.selectbox("Select document", list(documents.keys()), key="documents_selection")
        document = documents[selected_file]
        st.success("Document processed and added to the active search index.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Document type", str(document.get("file_type", "Unknown")).upper())
        c2.metric("Extracted characters", f"{document.get('character_count', 0):,}")
        c3.metric("Pages", document.get("page_count", "—"))

        st.divider()
        st.subheader("Extracted document content")
        st.text_area("Document text", document.get("text", ""), height=400)
        st.download_button(
            label="Download extracted text",
            data=document.get("text", ""),
            file_name=f"{selected_file.rsplit('.', 1)[0]}_extracted.txt",
            mime="text/plain",
        )

