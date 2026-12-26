"""Streamlit demo. Run: streamlit run app.py"""
import os
import uuid

import streamlit as st

st.set_page_config(page_title="Enterprise Knowledge Copilot", page_icon="🏢", layout="wide")

for key in ("LLM_API_KEY", "GROQ_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "QDRANT_URL", "QDRANT_API_KEY"):
    try:
        if key in st.secrets:
            os.environ.setdefault(key, str(st.secrets[key]))
    except Exception:  # no secrets file is fine
        break

from ekc.app_factory import create_copilot  # noqa: E402
from ekc.security import ROLES, TABLE_ACL  # noqa: E402

EXAMPLES = {
    "employee": ["How many days of annual leave do I get?", "How many vacation days can I carry forward?",
                 "What is the salary band for L2?"],
    "sales": ["What discount can I approve?", "Top customers by revenue", "Which warehouse has the desk lamp?"],
    "support": ["How was the payment gateway timeout fixed?", "Create a ticket for checkout page crash on iPhone",
                "How many customers are in Indore?"],
    "hr": ["What is the salary band for L2?", "Average salary by department", "How long is maternity leave?"],
    "admin": ["Total revenue by city", "What is the daily meal allowance?", "Which tickets mention the scanner?"],
}


@st.cache_resource(show_spinner="Loading company data and building the vector index...")
def load():
    return create_copilot()


copilot = load()
ss = st.session_state
ss.setdefault("session", uuid.uuid4().hex)

with st.sidebar:
    st.header("Sign in as")
    role = st.selectbox("Role", ROLES, help="Simulated. A real system would take this from SSO.")
    if ss.get("role") != role:
        ss.role, ss.history, ss.pending = role, [], None
    st.caption("Database tables this role can read: " + ", ".join(TABLE_ACL[role]))
    if st.button("New conversation", use_container_width=True, help="Clears follow-up memory"):
        ss.history, ss.pending = [], None
    st.divider()
    st.metric("Chunks in vector database", copilot.index.count())
    st.caption(f"Vector store: {copilot.index.backend}, hybrid dense + BM25")
    st.caption(f"Embeddings: {copilot.index.embed_name}")
    st.caption(f"Answers: {copilot.llm.model if copilot.llm.available else 'extractive (no LLM key set)'}")
    if copilot.llm.last_error:
        st.warning(f"Last LLM call failed ({copilot.llm.last_error[:80]}). Falling back to extractive answers.")

st.title("🏢 Enterprise Knowledge Copilot")
st.caption("LangGraph agent · LlamaIndex ingestion · Qdrant · documents, spreadsheet, SQL and ticket API. "
           "**Nimbus Retail is a fictional company and all data is synthetic.**")

chat, sources = st.tabs(["Chat", "Data sources and graph"])

with sources:
    st.table({"Source": ["Markdown / PDF / Word", "Excel", "SQLite database", "REST ticket API (local mock)"],
              "Connector": ["LlamaIndex Documents", "one Document per row", "guarded text-to-SQL",
                            "bearer token + pagination"]})
    st.code(copilot.graph.get_graph().draw_mermaid(), language="text")

with chat:
    cols = st.columns(3)
    clicked = None
    for col, example in zip(cols, EXAMPLES[role]):
        if col.button(example, use_container_width=True, key=f"{role}:{example}"):
            clicked = example
    typed = st.chat_input("Ask about policies, stock, orders or tickets. Follow-ups like 'what about Pune?' work too")
    question = typed or clicked

    if question:
        thread = f"{ss.session}:{uuid.uuid4().hex}"
        memory = [(q, r["answer"]) for q, r in ss.history[-3:]]  # follow-up context, oldest first
        result = copilot.ask(question, role, thread, history=memory)
        if "__interrupt__" in result:
            ss.pending = (thread, question, result["__interrupt__"][0].value)
        else:
            ss.history.append((question, result))

    if ss.pending:
        thread, asked, draft = ss.pending
        st.warning(f"**Approval needed.** Create a {draft['priority']} priority ticket: “{draft['title']}”?")
        yes, no = st.columns(2)
        approve = yes.button("Approve", type="primary", use_container_width=True)
        reject = no.button("Reject", use_container_width=True)
        if approve or reject:
            ss.history.append((asked, copilot.decide(thread, approve)))
            ss.pending = None
            st.rerun()

    for asked, result in reversed(ss.history):
        with st.chat_message("user"):
            st.write(asked)
        with st.chat_message("assistant"):
            st.markdown(result["answer"])
            if result.get("citations"):
                st.caption("Sources: " + ", ".join(result["citations"]))
            with st.expander("How the agent got there"):
                for step in result["trace"]:
                    st.text(step)
                if result.get("sql"):
                    st.code(result["sql"], language="sql")
                for e in result.get("evidence", []):
                    st.text(f"{e['source']} (score {e['score']})")
