"""
ui/components.py
Reusable Streamlit UI components for the compliance dashboard.
"""
from __future__ import annotations

import streamlit as st
from graph.schema import ComplianceDetermination


def render_status_badge(determination: ComplianceDetermination):
    """Renders the top-level coloured status badge."""
    config = {
        "CONFLICT": ("⚠️", "COMPLIANCE CONFLICT DETECTED", "#FEF2F2", "#DC2626"),
        "COMPLIANT": ("✅", "COMPLIANT", "#F0FDF4", "#16A34A"),
        "INSUFFICIENT_EVIDENCE": ("🔍", "INSUFFICIENT EVIDENCE", "#FEFCE8", "#CA8A04"),
    }
    icon, label, bg, border = config.get(
        determination.status,
        ("❓", determination.status, "#F9FAFB", "#6B7280"),
    )
    st.markdown(f"""
    <div style="background:{bg}; border:2px solid {border}; border-radius:12px;
                padding:20px; margin:12px 0;">
        <h2 style="margin:0; color:{border};">{icon} {label}</h2>
        <p style="margin:10px 0 0; font-size:15px; color:#374151;">{determination.summary}</p>
    </div>
    """, unsafe_allow_html=True)


def render_metrics_row(determination: ComplianceDetermination, elapsed_ms: float):
    """Renders the 4-metric summary row."""
    m1, m2, m3, m4 = st.columns(4)
    conf_pct = f"{determination.confidence * 100:.0f}%"
    delta_color = "normal"
    if determination.confidence >= 0.85:
        delta_color = "off"

    m1.metric("Confidence", conf_pct)
    m2.metric("Graph Hops", determination.hops_traversed)
    m3.metric("Evidence Docs", len(determination.evidence))
    m4.metric("Query Time", f"{elapsed_ms:.0f}ms")

    if determination.conflict_type:
        st.error(f"🔴 **Conflict Type:** {determination.conflict_type.value.replace('_', ' ').title()}")


def render_reasoning_chain(determination: ComplianceDetermination):
    """Renders the step-by-step reasoning chain."""
    if not determination.reasoning_chain:
        st.info("No step-by-step reasoning chain was produced.")
        return

    for i, step in enumerate(determination.reasoning_chain, 1):
        connector = "↓" if i < len(determination.reasoning_chain) else "🏁"
        st.markdown(f"""
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:8px;
                    padding:12px 16px; margin:6px 0; font-size:14px;">
            <b style="color:#6366F1;">Step {i}</b> &nbsp;
            <span style="color:#374151;">{step}</span>
        </div>
        {"<div style='text-align:center; color:#9CA3AF; font-size:18px; margin:2px 0;'>" + connector + "</div>" if i < len(determination.reasoning_chain) else ""}
        """, unsafe_allow_html=True)


def render_evidence_panel(determination: ComplianceDetermination):
    """Renders evidence cards with source attribution."""
    if not determination.evidence:
        st.info("No source documents retrieved.")
        return

    for i, ev in enumerate(determination.evidence, 1):
        score = ev.get("score", 0)
        bar = "█" * int(score * 10) + "░" * (10 - int(score * 10))
        st.markdown(f"""
        <div style="background:#FAFAFA; border-left:4px solid #6366F1;
                    padding:12px 16px; margin:8px 0; border-radius:0 8px 8px 0;">
            <div style="display:flex; justify-content:space-between; margin-bottom:6px;">
                <b style="color:#1E293B;">[{i}] {ev.get('source', 'Unknown')}</b>
                <span style="color:#6B7280; font-size:13px;">
                    Page {ev.get('page', '?')} &nbsp;|&nbsp;
                    Relevance: {score:.2f} <span style="font-family:monospace;">{bar}</span>
                </span>
            </div>
            <p style="color:#4B5563; font-size:13px; margin:0; line-height:1.6;">
                {ev.get('excerpt', '')}
            </p>
        </div>
        """, unsafe_allow_html=True)


def render_conflict_panel(determination: ComplianceDetermination):
    """Renders conflicting documents side-by-side."""
    if not determination.conflicting_docs:
        st.success("✅ No document conflicts detected.")
        return

    for conflict in determination.conflicting_docs:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div style="background:#EFF6FF; border:1px solid #BFDBFE;
                        border-radius:8px; padding:12px;">
                <b style="color:#1D4ED8;">📄 Document A</b><br>
                <span style="color:#374151;">{conflict.get('doc_a', 'Unknown')}</span>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div style="background:#FFF7ED; border:1px solid #FDBA74;
                        border-radius:8px; padding:12px;">
                <b style="color:#C2410C;">📄 Document B</b><br>
                <span style="color:#374151;">{conflict.get('doc_b', 'Unknown')}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#FEF2F2; border-left:4px solid #DC2626;
                    padding:12px 16px; margin:8px 0; border-radius:0 8px 8px 0;">
            <b style="color:#991B1B;">⚡ Contradiction:</b>
            <span style="color:#374151;"> {conflict.get('contradiction', '')}</span>
        </div>
        """, unsafe_allow_html=True)


def render_export_button(determination: ComplianceDetermination, query: str, elapsed_ms: float):
    """JSON export button for regulatory submission."""
    import json, time
    report = {
        "query": query,
        "status": determination.status,
        "confidence": determination.confidence,
        "conflict_type": determination.conflict_type.value if determination.conflict_type else None,
        "summary": determination.summary,
        "reasoning_chain": determination.reasoning_chain,
        "conflicting_docs": determination.conflicting_docs,
        "evidence": determination.evidence,
        "recommended_action": determination.recommended_action,
        "hops_traversed": determination.hops_traversed,
        "elapsed_ms": round(elapsed_ms, 1),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    st.download_button(
        label="⬇️ Export Compliance Report (JSON)",
        data=json.dumps(report, indent=2),
        file_name=f"compliance_report_{int(time.time())}.json",
        mime="application/json",
        use_container_width=True,
    )
