"""
ui/app.py
Streamlit compliance analysis UI.
Shows reasoning path, evidence trail, conflict report, and graph visualisation.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
import streamlit as st

from graph.neo4j_client import neo4j_client
from agents.graph_agent import engine
from graph.schema import ComplianceDetermination
from retrieval.vector_store import vector_store

# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GraphRAG Compliance Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .status-conflict {
        background: #FEF2F2; border: 2px solid #DC2626;
        border-radius: 12px; padding: 20px; margin: 12px 0;
    }
    .status-compliant {
        background: #F0FDF4; border: 2px solid #16A34A;
        border-radius: 12px; padding: 20px; margin: 12px 0;
    }
    .status-insufficient {
        background: #FEFCE8; border: 2px solid #CA8A04;
        border-radius: 12px; padding: 20px; margin: 12px 0;
    }
    .hop-card {
        background: #F8FAFC; border: 1px solid #E2E8F0;
        border-radius: 8px; padding: 12px; margin: 6px 0;
        font-family: monospace; font-size: 13px;
    }
    .evidence-card {
        background: #FAFAFA; border-left: 4px solid #6366F1;
        padding: 12px; margin: 8px 0; border-radius: 0 8px 8px 0;
    }
    .conflict-card {
        background: #FFF7ED; border-left: 4px solid #EA580C;
        padding: 12px; margin: 8px 0; border-radius: 0 8px 8px 0;
    }
    .metric-pill {
        display: inline-block;
        padding: 4px 12px; border-radius: 20px;
        font-size: 13px; font-weight: 600; margin: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ GraphRAG Engine")
    st.markdown("---")

    # System status
    st.markdown("### System Status")
    try:
        if not hasattr(st.session_state, "neo4j_connected"):
            st.session_state.neo4j_connected = neo4j_client.connect()
        if st.session_state.neo4j_connected:
            st.success("Neo4j Connected")
        else:
            st.error("Neo4j Offline")
    except Exception:
        st.error("Neo4j Offline")

    try:
        chunk_count = vector_store.count()
        st.success(f"ChromaDB: {chunk_count} chunks")
    except Exception:
        st.warning("ChromaDB Not Ready")

    st.markdown("---")
    st.markdown("### Quick Queries")
    demo_queries = [
        "Did the Q3 marketing spend approved by Marcus violate our 2022 Vendor exclusivity clause?",
        "What is Marcus Chen's current signing authority for Marketing/Vendor spend?",
        "Does the SupplierX contract restrict our ability to work with other marketing vendors?",
        "What does Board Resolution 2023-14 say about VP Procurement authority?",
    ]
    for q in demo_queries:
        if st.button(q[:60] + "...", key=q, use_container_width=True):
            st.session_state.demo_query = q

    st.markdown("---")
    st.markdown("### Settings")
    max_iter = st.slider("Max retrieval iterations", 1, 3, 2)
    show_raw_ctx = st.checkbox("Show raw context", False)

# ─── Main Content ─────────────────────────────────────────────────────────────

st.markdown("# 🔍 GraphRAG Compliance Engine")
st.markdown(
    "Multi-hop relational reasoning across your enterprise knowledge graph. "
    "**Provably compliant, not just probably correct.**"
)
st.markdown("---")

# Query input
query_value = st.session_state.get("demo_query", "")
query = st.text_area(
    "Compliance Query",
    value=query_value,
    height=80,
    placeholder="Did the Q3 marketing spend approved by Marcus violate our 2022 Vendor exclusivity clause?",
    help="Ask any compliance question. The engine will traverse the knowledge graph to find multi-hop relationship chains.",
)

col1, col2, col3 = st.columns([2, 1, 4])
with col1:
    run_button = st.button("🔎 Analyse", type="primary", use_container_width=True)
with col2:
    clear_button = st.button("Clear", use_container_width=True)

if clear_button:
    st.session_state.pop("demo_query", None)
    st.session_state.pop("last_result", None)
    st.rerun()

# ─── Run Analysis ─────────────────────────────────────────────────────────────

if run_button and query.strip():
    st.session_state.pop("demo_query", None)

    with st.spinner("🧠 Running GraphRAG pipeline..."):
        start = time.time()
        progress_bar = st.progress(0, "Phase A: Vector anchor search...")
        time.sleep(0.3)
        progress_bar.progress(25, "Phase B: Graph traversal (multi-hop)...")

        result: ComplianceDetermination = engine.query(query, max_iterations=max_iter)

        progress_bar.progress(75, "Phase C: CRAG validation...")
        time.sleep(0.2)
        progress_bar.progress(90, "Critic Agent: conflict detection...")
        time.sleep(0.3)
        progress_bar.progress(100, "Complete.")

        elapsed = (time.time() - start) * 1000
        st.session_state.last_result = result
        st.session_state.last_elapsed = elapsed
        st.session_state.last_query = query

# ─── Display Results ──────────────────────────────────────────────────────────

if "last_result" in st.session_state:
    result: ComplianceDetermination = st.session_state.last_result
    elapsed = st.session_state.get("last_elapsed", 0)
    last_query = st.session_state.get("last_query", "")

    st.markdown("---")

    # Status banner
    status_icons = {
        "CONFLICT": "⚠️",
        "COMPLIANT": "✅",
        "INSUFFICIENT_EVIDENCE": "⚠️",
    }
    status_classes = {
        "CONFLICT": "status-conflict",
        "COMPLIANT": "status-compliant",
        "INSUFFICIENT_EVIDENCE": "status-insufficient",
    }
    status_labels = {
        "CONFLICT": "COMPLIANCE CONFLICT DETECTED",
        "COMPLIANT": "COMPLIANT",
        "INSUFFICIENT_EVIDENCE": "INSUFFICIENT EVIDENCE",
    }

    icon = status_icons.get(result.status, "❓")
    css_class = status_classes.get(result.status, "status-insufficient")
    label = status_labels.get(result.status, result.status)

    st.markdown(f"""
    <div class="{css_class}">
        <h2 style="margin: 0;">{icon} {label}</h2>
        <p style="margin: 8px 0 0; font-size: 16px;">{result.summary}</p>
    </div>
    """, unsafe_allow_html=True)

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence", f"{result.confidence * 100:.0f}%")
    m2.metric("Hops Traversed", result.hops_traversed)
    m3.metric("Evidence Docs", len(result.evidence))
    m4.metric("Time", f"{elapsed:.0f}ms")

    if result.conflict_type:
        st.error(f"🔴 Conflict Type: **{result.conflict_type.value}**")

    st.markdown("---")

    # ─── Tabs ──────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "🔗 Reasoning Path",
        "📜 Evidence",
        "⚡ Conflicts",
        "✅ Recommended Action",
    ])

    # Tab 1: Reasoning path (graph hops)
    with tabs[0]:
        st.markdown("### Knowledge Graph Traversal Chain")
        st.markdown(
            "Each hop represents a traversed relationship in the knowledge graph. "
            "This is the **audit trail** that proves how the determination was reached."
        )

        if result.reasoning_chain:
            for i, step in enumerate(result.reasoning_chain, 1):
                st.markdown(f"""
                <div class="hop-card">
                    <b>Step {i}:</b> {step}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No reasoning chain available — the Critic could not produce step-by-step reasoning.")

    # Tab 2: Evidence
    with tabs[1]:
        st.markdown("### Source Document Evidence")
        st.markdown("Every piece of evidence is traced to its source document, page, and relevance score.")

        if result.evidence:
            for i, ev in enumerate(result.evidence, 1):
                score = ev.get("score", 0)
                bar = "█" * int(score * 10) + "░" * (10 - int(score * 10))
                st.markdown(f"""
                <div class="evidence-card">
                    <b>[{i}] {ev.get('source', 'Unknown')}</b>
                    &nbsp;|&nbsp; Page {ev.get('page', '?')}
                    &nbsp;|&nbsp; Relevance: {score:.2f} {bar}<br>
                    <span style="color: #4B5563; font-size: 13px;">{ev.get('excerpt', '')}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No evidence documents retrieved.")

    # Tab 3: Conflicts
    with tabs[2]:
        st.markdown("### Conflicting Documents")
        if result.conflicting_docs:
            for conflict in result.conflicting_docs:
                st.markdown(f"""
                <div class="conflict-card">
                    <b>📄 Document A:</b> {conflict.get('doc_a', 'Unknown')}<br>
                    <b>📄 Document B:</b> {conflict.get('doc_b', 'Unknown')}<br>
                    <b>⚡ Contradiction:</b> {conflict.get('contradiction', '')}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("No document conflicts detected.")

    # Tab 4: Recommended Action
    with tabs[3]:
        st.markdown("### Recommended Action")
        if result.recommended_action:
            st.warning(f"🎯 {result.recommended_action}")
        else:
            st.info("No specific action recommended.")

        if result.status == "CONFLICT":
            st.markdown("#### Standard Conflict Response Checklist")
            st.markdown("""
- [ ] Escalate to Legal team within 24 hours
- [ ] Freeze the related transaction pending review
- [ ] Notify CFO if spend threshold exceeded
- [ ] Document conflict in compliance log
- [ ] Export this report for regulatory submission
            """)

        # Export
        st.markdown("---")
        if st.button("📋 Export Report (JSON)", use_container_width=True):
            import json
            report = {
                "query": last_query,
                "status": result.status,
                "confidence": result.confidence,
                "conflict_type": result.conflict_type.value if result.conflict_type else None,
                "summary": result.summary,
                "reasoning_chain": result.reasoning_chain,
                "conflicting_docs": result.conflicting_docs,
                "evidence": result.evidence,
                "recommended_action": result.recommended_action,
                "hops_traversed": result.hops_traversed,
                "elapsed_ms": elapsed,
            }
            st.download_button(
                "⬇️ Download JSON",
                data=json.dumps(report, indent=2),
                file_name=f"compliance_report_{int(time.time())}.json",
                mime="application/json",
            )

    if show_raw_ctx:
        with st.expander("Raw context (debug)"):
            st.json(result.dict())

# ─── Empty State ───────────────────────────────────────────────────────────────

if "last_result" not in st.session_state and not run_button:
    st.markdown("""
    <div style="text-align: center; padding: 60px 20px; color: #9CA3AF;">
        <h2>🔍</h2>
        <h3>Enter a compliance query to begin</h3>
        <p>Or use a quick query from the sidebar</p>
    </div>
    """, unsafe_allow_html=True)
