"""
ui/visualizer.py
Reasoning path and knowledge graph visualiser for Streamlit.
Uses streamlit-agraph for interactive graph rendering.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graph.schema import ComplianceDetermination, TraversalHop

# Node colour map by entity type
NODE_COLORS = {
    "Person":        "#6366F1",   # indigo
    "Role":          "#8B5CF6",   # violet
    "Policy":        "#EC4899",   # pink
    "Resolution":    "#F43F5E",   # rose
    "Document":      "#3B82F6",   # blue
    "Clause":        "#0EA5E9",   # sky
    "Vendor":        "#10B981",   # emerald
    "SpendCategory": "#F59E0B",   # amber
    "Transaction":   "#EF4444",   # red (flagged)
    "Default":       "#6B7280",   # gray
}

CONFLICT_COLOR = "#DC2626"
COMPLIANT_COLOR = "#16A34A"


def build_agraph_data(determination: ComplianceDetermination) -> tuple[list, list]:
    """
    Convert a ComplianceDetermination into agraph Node and Edge lists.
    Returns (nodes, edges) for streamlit_agraph.
    """
    try:
        from streamlit_agraph import Node, Edge
    except ImportError:
        return [], []

    nodes_dict: dict[str, "Node"] = {}
    edges: list["Edge"] = []

    hops = []
    # Try to get hops from traversal
    if determination.traversal and determination.traversal.hops:
        hops = determination.traversal.hops

    # If no traversal stored but reasoning chain exists, build synthetic hops
    # from the reasoning chain text (fallback)
    if not hops and determination.reasoning_chain:
        hops = _synthetic_hops_from_chain(determination.reasoning_chain)

    edge_color = CONFLICT_COLOR if determination.status == "CONFLICT" else "#9CA3AF"

    for hop in hops:
        # Source node
        if hop.from_entity not in nodes_dict:
            color = NODE_COLORS.get(hop.from_type, NODE_COLORS["Default"])
            nodes_dict[hop.from_entity] = Node(
                id=hop.from_entity,
                label=hop.from_entity,
                size=20,
                color=color,
                font={"color": "#FFFFFF", "size": 12},
            )
        # Target node
        if hop.to_entity not in nodes_dict:
            color = NODE_COLORS.get(hop.to_type, NODE_COLORS["Default"])
            # Highlight terminal conflict node
            if determination.status == "CONFLICT" and hop == hops[-1]:
                color = CONFLICT_COLOR
            nodes_dict[hop.to_entity] = Node(
                id=hop.to_entity,
                label=hop.to_entity,
                size=20,
                color=color,
                font={"color": "#FFFFFF", "size": 12},
            )
        # Edge
        edges.append(Edge(
            source=hop.from_entity,
            target=hop.to_entity,
            label=hop.relationship.replace("_", " "),
            color=edge_color,
            font={"size": 10},
        ))

    return list(nodes_dict.values()), edges


def _synthetic_hops_from_chain(chain: list[str]) -> list[TraversalHop]:
    """
    Build minimal TraversalHop list from reasoning chain strings.
    Used as fallback when full traversal isn't stored.
    """
    hops = []
    for i, step in enumerate(chain[:-1]):
        hops.append(TraversalHop(
            from_entity=f"Step {i+1}",
            from_type="Default",
            relationship="LEADS_TO",
            to_entity=f"Step {i+2}",
            to_type="Default",
        ))
    return hops


def render_agraph(determination: ComplianceDetermination):
    """Render interactive graph in Streamlit. Call inside a Streamlit context."""
    try:
        import streamlit as st
        from streamlit_agraph import agraph, Config

        nodes, edges = build_agraph_data(determination)
        if not nodes:
            st.info("No graph traversal data to visualise.")
            return

        config = Config(
            width=700,
            height=400,
            directed=True,
            physics=True,
            hierarchical=False,
            nodeHighlightBehavior=True,
            highlightColor="#F3F4F6",
            collapsible=False,
            node={"labelProperty": "label"},
            link={"labelProperty": "label", "renderLabel": True},
        )
        agraph(nodes=nodes, edges=edges, config=config)

    except ImportError:
        import streamlit as st
        st.info("Install streamlit-agraph for interactive graph visualisation: pip install streamlit-agraph")
