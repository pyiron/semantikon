from hashlib import sha256
from html import escape

import networkx as nx
from graphviz import Digraph
from rdflib import OWL, RDF, RDFS, BNode, Graph, Literal, URIRef
from rdflib.term import Node


def _get_triples(graph: Graph):
    rest_types = {
        "tapered": "owl:someValuesFrom",
        "dashed": "owl:allValuesFrom",
        "bold": "owl:hasValue",
    }
    query = """
    SELECT ?parent ?property ?child WHERE {
        ?parent rdfs:subClassOf ?bnode .
        ?bnode a owl:Restriction .
        ?bnode owl:onProperty ?property .
        ?bnode R_TYPE ?child .
    }"""
    for style, rest in rest_types.items():
        for subj, pred, obj in graph.query(query.replace("R_TYPE", rest)):
            yield subj, pred, obj, style


def _rename_predicate(pred: str) -> str:
    edge_dict = {
        "bfo:0000051": "bfo:has_part",
        "bfo:0000063": "bfo:precedes",
        "iao:0000235": "iao:denoted_by",
        "obi:0000293": "obi:has_specified_input",
        "obi:0000299": "obi:has_specified_output",
        "obi:0001927": "obi:specifies_values_of",
        "ro:0000057": "ro:has_participant",
    }
    return edge_dict.get(*2 * [pred])


def _color_predicate(pred: str) -> str:
    edge_dict = {
        "bfo:has_part": "darkblue",
        "bfo:precedes": "brown",
        "iao:denoted_by": "darkgreen",
        "obi:has_specified_input": "darkorange",
        "obi:has_specified_output": "darkcyan",
        "obi:specifies_values_of": "darkviolet",
        "ro:has_participant": "darkolivegreen",
    }
    return edge_dict.get(pred, "black")


def _get_node_color(comp: str, graph: Graph) -> str:
    subclass_dict = {
        "bfo:0000015": "lightpink",
        "obi:0001933": "lightyellow",
        "pmdco:0000066": "lightgreen",
        "pmdco:0000067": "lightblue",
    }
    type_dict = {"iao:0000591": "lightsalmon"}
    for pred, d in zip([RDFS.subClassOf, RDF.type], [subclass_dict, type_dict]):
        parent_classes = [
            item for item in graph.objects(comp, pred) if isinstance(item, URIRef)
        ]
        for cl in parent_classes:
            if graph.qname(cl) in d:
                return d[graph.qname(cl)]
    return "white"


def _is_class(term: URIRef, graph: Graph) -> bool:
    if (term, RDF.type, OWL.Class) in graph:
        return True
    if len(list(graph.objects(term, RDF.type))) > 0:
        return False
    if len(list(graph.subjects(OWL.hasValue, term))) > 0:
        return False
    return True


def _rdflib_to_nx(graph: Graph) -> nx.DiGraph:
    G = nx.DiGraph()
    for subj, pred, obj, style in _get_triples(graph):
        for part in [subj, obj]:
            if part in G.nodes:
                continue
            G.add_node(
                graph.qname(part),
                fillcolor=_get_node_color(part, graph),
                style="filled" if _is_class(part, graph) else "filled,rounded,dashed",
                shape="box",
            )
        label = _rename_predicate(graph.qname(pred))
        color = _color_predicate(label)
        G.add_edge(
            graph.qname(subj),
            graph.qname(obj),
            label=label,
            style=style,
            color=color,
            fontcolor=color,
        )
    return G


def visualize_recipe(graph: Graph) -> Digraph:
    G = _rdflib_to_nx(graph)
    dot = Digraph()
    for node, data in G.nodes.data():
        dot.node(sha256(node.encode()).hexdigest(), node, **data)
    for subj, obj, data in G.edges.data():
        dot.edge(
            sha256(subj.encode()).hexdigest(), sha256(obj.encode()).hexdigest(), **data
        )
    return dot


def visualize_instance(graph: Graph):
    """Show an expandable instance graph in a Jupyter notebook.

    Click a node to show or hide its outgoing triples. Hover over an arrow to
    see its predicates. A live kernel and the visualization extra are required.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Install the notebook visualization dependencies with "
            "`pip install semantikon[visualization]`."
        ) from exc

    has_part = URIRef("http://purl.obolibrary.org/obo/BFO_0000051")
    parents = set(graph.subjects(has_part, None))
    parts = set(graph.objects(None, has_part))
    roots = parents - parts
    if not roots:
        subjects = {
            s for s in graph.subjects() if (s, RDF.type, OWL.Class) not in graph
        }
        roots = subjects - set(graph.objects()) or subjects

    def label(term: Node) -> str:
        if isinstance(term, Literal):
            return str(term)
        name = graph.value(term, RDFS.label)
        if name is None and isinstance(term, BNode):
            for kind in graph.objects(term, RDF.type):
                name = graph.value(kind, RDFS.label)
                if name is None and isinstance(kind, URIRef):
                    return graph.qname(kind)
                if name is not None:
                    break
        if name is not None:
            return str(name)
        if isinstance(term, URIRef):
            return graph.qname(term)
        return term.n3()

    try:
        fig = go.FigureWidget(
            data=[
                go.Scatter(mode="markers", marker={"size": 12, "opacity": 0.01}),
                go.Scatter(mode="markers+text", textposition="top center"),
            ]
        )
    except ImportError as exc:
        raise ImportError(
            "Install the notebook visualization dependencies with "
            "`pip install semantikon[visualization]`."
        ) from exc
    fig.update_layout(
        showlegend=False,
        hovermode="closest",
        xaxis={"visible": False},
        yaxis={"visible": False},
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
    )
    expanded: set[Node] = set()
    visible_nodes: list[Node] = []

    def render():
        nonlocal visible_nodes
        visible = nx.DiGraph()
        visible.add_nodes_from(roots)
        pending = list(roots)
        visited: set[Node] = set()
        while pending:
            subject = pending.pop()
            if subject in visited:
                continue
            visited.add(subject)
            if subject in expanded:
                for predicate, obj in graph.predicate_objects(subject):
                    if not visible.has_edge(subject, obj):
                        visible.add_edge(subject, obj, predicates=[])
                    visible[subject][obj]["predicates"].append(predicate)
                    pending.append(obj)
        expanded.intersection_update(visible.nodes)
        visible_nodes = sorted(visible.nodes, key=lambda node: node.n3())
        positions = nx.spring_layout(visible, seed=42)
        arrows, edge_x, edge_y, edge_hover = [], [], [], []
        for source, target, data in visible.edges(data=True):
            x0, y0 = positions[source]
            x1, y1 = positions[target]
            arrows.append(
                {
                    "x": x1,
                    "y": y1,
                    "ax": x0,
                    "ay": y0,
                    "xref": "x",
                    "yref": "y",
                    "axref": "x",
                    "ayref": "y",
                    "text": "",
                    "showarrow": True,
                    "arrowhead": 2,
                    "arrowsize": 1,
                    "arrowwidth": 1,
                    "standoff": 10,
                }
            )
            edge_x.append((x0 + x1) / 2)
            edge_y.append((y0 + y1) / 2)
            edge_hover.append(
                "<br>".join(
                    escape(_rename_predicate(graph.qname(predicate)))
                    for predicate in data["predicates"]
                )
            )
        names = [label(node) for node in visible_nodes]
        with fig.batch_update():
            fig.layout.annotations = arrows
            fig.data[0].x, fig.data[0].y = edge_x, edge_y
            fig.data[0].hovertext = edge_hover
            fig.data[0].hoverinfo = "text"
            fig.data[1].x = [positions[node][0] for node in visible_nodes]
            fig.data[1].y = [positions[node][1] for node in visible_nodes]
            fig.data[1].text = [escape(name[:50]) for name in names]
            fig.data[1].hovertext = [escape(name) for name in names]
            fig.data[1].hoverinfo = "text"
            fig.data[1].marker = {
                "size": 18,
                "color": [
                    "#73b37c" if node in expanded else "#79a7c2"
                    for node in visible_nodes
                ],
            }

    def on_click(trace, points, selector):
        if not points.point_inds:
            return
        node = visible_nodes[points.point_inds[0]]
        if node in expanded:
            expanded.remove(node)
        elif next(graph.predicate_objects(node), None) is not None:
            expanded.add(node)
        render()

    fig.data[1].on_click(on_click)
    render()
    return fig
