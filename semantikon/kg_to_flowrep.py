from __future__ import annotations

import copy
import hashlib
import itertools
from typing import Any, cast

import flowrep as fr
import networkx as nx
from pyiron_snippets import retrieve
from rdflib import OWL, RDF, RDFS, Graph, Literal, URIRef, term
from rdflib.collection import Collection
from rdflib.namespace import SH

from semantikon.flowrep_to_networkx import (
    SemantikonDiGraph,
    TNodeData,
    TOutputData,
)
from semantikon.graph_nodes import IO, Input, Node, Output
from semantikon.ontology import _NODE_TYPE_CLASSES, SNS, _literal_to_constant


def _flowrep_recipe_from_callable(function: Any, *, node_type: str):
    if hasattr(function, "flowrep_recipe"):
        return function.flowrep_recipe
    decorator = fr.tools.atomic if node_type == "atomic" else fr.tools.workflow
    return decorator(function).flowrep_recipe


def _graph_to_function(graph: Graph, f_node: URIRef) -> dict[str, Any]:
    """
    Extract function metadata from an RDF graph produced by ``_function_to_graph``.

    Args:
        graph (Graph): RDF graph containing function metadata.
        f_node (URIRef): Function node to extract.

    Returns:
        dict[str, Any]: Data payload compatible with ``_function_to_graph``.
    """

    def _to_python(value: term.Node | None) -> Any:
        return value.toPython() if isinstance(value, Literal) else value

    def _restriction_pairs(node: term.IdentifiedNode) -> tuple[tuple[URIRef, Any], ...]:
        return tuple(
            (cast(URIRef, p), _to_python(o)) for p, o in graph.predicate_objects(node)
        )

    if (f_node, RDF.type, SNS.workflow_function) not in graph:
        raise ValueError(f"Function node {f_node!r} is not present in the graph.")

    function_name_nodes = [
        node
        for node in graph.objects(f_node, SNS.denoted_by)
        if (node, RDF.type, SNS.function_name) in graph
    ]
    if len(function_name_nodes) != 1:
        raise ValueError("Expected exactly one function name node.")
    qualname = graph.value(function_name_nodes[0], SNS.has_value)
    if qualname is None:
        raise ValueError("Function name node is missing `SNS.has_value`.")

    data: dict[str, Any] = {"qualname": cast(Literal, qualname).toPython()}

    docstring_nodes = [
        node
        for node in graph.subjects(SNS.is_about, f_node)
        if (node, RDF.type, SNS.textual_entity) in graph
    ]
    if len(docstring_nodes) > 1:
        raise ValueError("Expected at most one docstring node.")
    if len(docstring_nodes) == 1:
        docstring = graph.value(docstring_nodes[0], SNS.has_value)
        if docstring is not None:
            data["docstring"] = cast(Literal, docstring).toPython()

    hash_nodes = [
        node
        for node in graph.objects(f_node, SNS.denoted_by)
        if (node, RDF.type, SNS.identifier) in graph
    ]
    if len(hash_nodes) > 1:
        raise ValueError("Expected at most one hash node.")
    if len(hash_nodes) == 1:
        hash_value = graph.value(hash_nodes[0], SNS.has_value)
        if hash_value is not None:
            data["hash"] = cast(Literal, hash_value).toPython()

    module_nodes = [
        node
        for node in graph.objects(f_node, SNS.denoted_by)
        if (node, RDF.type, SNS.import_path) in graph
    ]
    if len(module_nodes) > 1:
        raise ValueError("Expected at most one module node.")
    if len(module_nodes) == 1:
        module = graph.value(module_nodes[0], SNS.has_value)
        if module is not None:
            data["module"] = cast(Literal, module).toPython()

    instance_nodes = [node for node in graph.objects(f_node, SNS.is_about)]
    if len(instance_nodes) > 1:
        raise ValueError("Expected at most one instance node.")
    uri: URIRef | None = None
    if len(instance_nodes) == 1:
        instance_types = list(graph.objects(instance_nodes[0], RDF.type))
        if len(instance_types) > 1:
            raise ValueError("Expected at most one RDF type for the function instance.")
        if len(instance_types) == 1:
            uri = cast(URIRef, instance_types[0])

    input_args: list[dict[str, Any]] = []
    output_args: list[dict[str, Any]] = []

    for arg_node in graph.objects(f_node, SNS.has_part):
        if (arg_node, RDF.type, SNS.input_specification) in graph:
            target = input_args
        elif (arg_node, RDF.type, SNS.output_specification) in graph:
            target = output_args
        else:
            continue

        arg_data: dict[str, Any] = {}
        local_identifier = graph.value(arg_node, SNS.local_identifier)
        if local_identifier is not None:
            arg_data["arg"] = cast(Literal, local_identifier).toPython()
        position = graph.value(arg_node, SNS.has_parameter_position)
        if position is not None:
            arg_data["position"] = cast(Literal, position).toPython()
        default = graph.value(arg_node, SNS.has_default_literal_value)
        if default is not None:
            arg_data["default"] = cast(Literal, default).toPython()

        uri_restrictions = [
            restriction_node
            for restriction_node in graph.objects(arg_node, RDF.type)
            if (restriction_node, RDF.type, OWL.Restriction) in graph
            and (restriction_node, OWL.onProperty, SNS.is_about) in graph
            and graph.value(restriction_node, OWL.allValuesFrom) is not None
        ]
        if len(uri_restrictions) > 1:
            raise ValueError("Expected at most one URI restriction per argument.")
        if len(uri_restrictions) == 1:
            arg_data["uri"] = cast(
                URIRef, graph.value(uri_restrictions[0], OWL.allValuesFrom)
            )

        restrictions = []
        for restriction_node in graph.objects(arg_node, SNS.has_constraint):
            if (restriction_node, RDF.type, OWL.Restriction) in graph:
                pairs = tuple(
                    pair
                    for pair in _restriction_pairs(
                        cast(term.IdentifiedNode, restriction_node)
                    )
                    if pair[0] != RDF.type
                )
            elif (restriction_node, RDF.type, SH.NodeShape) in graph:
                property_shape = graph.value(restriction_node, SH.property)
                if property_shape is None:
                    continue
                pairs = tuple(
                    pair
                    for pair in _restriction_pairs(
                        cast(term.IdentifiedNode, property_shape)
                    )
                    if pair[0] != RDF.type
                )
            else:
                continue
            restrictions.append(pairs)
        if len(restrictions) > 0:
            arg_data["restrictions"] = tuple(restrictions)

        target.append(arg_data)

    input_args.sort(key=lambda d: (d.get("position", 10**9), str(d.get("arg", ""))))
    output_args.sort(key=lambda d: (d.get("position", 10**9), str(d.get("arg", ""))))
    return {
        "f_node": f_node,
        "data": data,
        "input_args": input_args,
        "output_args": output_args,
        "uri": uri,
    }


def _networkx_to_flowrep(G: SemantikonDiGraph) -> fr.schemas.WorkflowRecipe:
    """
    Convert a SemantikonDiGraph into flowrep WorkflowRecipe.

    Args:
        G (SemantikonDiGraph): Graph to convert, using Semantikon node/edge attributes.

    Returns:
        fr.schemas.WorkflowRecipe: Reconstructed workflow recipe.
    """

    def _get_function_from_dict(func_dict: Any) -> Any:
        """Try to reconstruct the function from the stored metadata."""
        if not isinstance(func_dict, dict):
            return func_dict

        module = func_dict.get("module")
        qualname = func_dict.get("qualname")
        if not module or not qualname:
            raise ValueError(
                f"Cannot reconstruct function; missing 'module'/'qualname' in {func_dict!r}"
            )

        fqn = f"{module}.{qualname}"
        try:
            return retrieve.import_from_string(fqn)
        except Exception as exc:
            raise ImportError(
                f"Failed to import {fqn!r} while reconstructing a workflow from"
                + " a knowledge graph."
            ) from exc

    def _normalize_output_label(label: str, recipe_outputs: list[str]) -> str:
        if label == "output" and recipe_outputs == ["output_0"]:
            return "output_0"
        return label

    def _sorted_ports(node_name: Node, ports) -> list[str]:
        return [
            G.nodes[n].get("recipe_port", n.port)
            for n in sorted(
                (p for p in ports if isinstance(p, IO) and p.node == node_name),
                key=lambda x: G.nodes[x]["position"],
            )
        ]

    def _process_control(node_name: Node, node_type: str):
        if not G.nodes[node_name].get("recipe_structure"):
            raise ValueError(
                f"Control-flow recipe metadata is missing for {node_name}; "
                "regenerate the knowledge graph with a version that records it."
            )
        children = [
            node
            for node in G.nodes
            if isinstance(node, Node) and node.owner == node_name
        ]

        def part(kind: str, *, optional: bool = False):
            matches = [node for node in children if G.get_type(node) == kind]
            if len(matches) != 1:
                if optional and not matches:
                    return None
                raise ValueError(f"{node_name} requires exactly one {kind} part.")
            node = matches[0]
            return fr.schemas.LabeledRecipe(
                label=G.nodes[node].get("recipe_label", node.name),
                recipe=_process_node(node),
            )

        condition = part("condition")
        body = part("if" if node_type == "if_else" else "body")
        assert condition is not None and body is not None
        otherwise = part("else", optional=True) if node_type == "if_else" else None
        child_labels = {
            node: G.nodes[node].get("recipe_label", node.name) for node in children
        }
        child_recipes = {
            condition.label: condition.recipe,
            body.label: body.recipe,
        }
        if otherwise is not None:
            child_recipes[otherwise.label] = otherwise.recipe
        inputs = _sorted_ports(node_name, G.predecessors(node_name))
        outputs = _sorted_ports(node_name, G.successors(node_name))
        input_edges: fr.schemas.InputEdges = {}
        output_sources: dict[fr.schemas.OutputTarget, list[tuple[int, Any]]] = {}
        for source, target, edge in G.edges(data=True):
            if "recipe_order" not in edge:
                continue
            if (
                isinstance(source, Input)
                and source.node == node_name
                and isinstance(target, Input)
                and target.node in child_labels
            ):
                input_edges[
                    fr.schemas.TargetHandle(
                        node=child_labels[target.node], port=target.port
                    )
                ] = fr.schemas.InputSource(port=source.port)
            elif (
                isinstance(source, Output)
                and source.node in child_labels
                and isinstance(target, Output)
                and target.node == node_name
            ):
                label = child_labels[source.node]
                output_target = fr.schemas.OutputTarget(
                    port=_normalize_output_label(target.port, outputs)
                )
                output_sources.setdefault(output_target, []).append(
                    (
                        edge["recipe_order"],
                        fr.schemas.SourceHandle(
                            node=label,
                            port=_normalize_output_label(
                                source.port, child_recipes[label].outputs
                            ),
                        ),
                    )
                )
        case = fr.schemas.ConditionalCase(
            condition=condition,
            body=body,
            condition_output=G.nodes[node_name].get("condition_output"),
        )
        description = G.nodes[node_name].get("recipe_description")
        if node_type == "if_else":
            return fr.schemas.IfRecipe(
                inputs=inputs,
                outputs=outputs,
                description=description,
                cases=[case],
                else_case=otherwise,
                input_edges=input_edges,
                prospective_output_edges={
                    target: [source for _, source in sorted(sources)]
                    for target, sources in output_sources.items()
                },
            )
        return fr.schemas.WhileRecipe(
            inputs=inputs,
            outputs=outputs,
            description=description,
            case=case,
            input_edges=input_edges,
            output_edges={
                target: sources[0][1] for target, sources in output_sources.items()
            },
        )

    def _process_for_each(node_name: Node) -> fr.schemas.ForEachRecipe:
        """
        Collapse the distributor / body / collector structure of a for-each node
        back into the edges of a ``ForEachRecipe``.
        """
        children = {
            c.name: c for c in G.nodes if isinstance(c, Node) and c.owner == node_name
        }
        distributors = {
            n.name: n for n in children.values() if G.get_type(n) == "distributor"
        }
        collectors = {
            n.name: n for n in children.values() if G.get_type(n) == "collector"
        }
        bodies = [
            n
            for n in children.values()
            if n.name not in distributors and n.name not in collectors
        ]
        if len(bodies) != 1:
            raise ValueError(
                f"A for-each node needs exactly one body, but {node_name} has"
                f" {[b.name for b in bodies]}."
            )
        body = bodies[0]
        body_recipe = _process_node(body)

        # Parent port feeding each distributor
        parent_port: dict[str, str] = {}
        input_edges: fr.schemas.InputEdges = {}
        for u in G.nodes:
            if not (isinstance(u, Input) and u.node == node_name):
                continue
            for v in G.successors(u):
                if not isinstance(v, Input):
                    continue
                if v.node.name in distributors and v.node.owner == node_name:
                    parent_port[v.node.name] = u.port
                elif v.node == body:
                    input_edges[
                        fr.schemas.TargetHandle(node=body.name, port=v.port)
                    ] = fr.schemas.InputSource(port=u.port)

        zipped: list[tuple[int, str]] = []
        for name, dist in distributors.items():
            out = Output(node=dist, port="item")
            for v in G.successors(out):
                if isinstance(v, Input) and v.node == body:
                    input_edges[
                        fr.schemas.TargetHandle(node=body.name, port=v.port)
                    ] = fr.schemas.InputSource(port=parent_port[name])
                    (dist_in,) = G.predecessors(dist)
                    zipped.append((G.nodes[dist_in]["position"], v.port))

        sorted_output = _sorted_ports(node_name, G.successors(node_name))
        output_edges: fr.schemas.OutputEdges = {}
        for coll in collectors.values():
            (source,) = [
                p
                for p in G.predecessors(Input(node=coll, port="item"))
                if isinstance(p, Output)
            ]
            target_ports = [
                v.port
                for v in G.successors(Output(node=coll, port="items"))
                if isinstance(v, Output) and v.node == node_name
            ]
            if source.node == body:
                handle: fr.schemas.SourceHandle | fr.schemas.InputSource = (
                    fr.schemas.SourceHandle(
                        node=body.name,
                        port=_normalize_output_label(source.port, body_recipe.outputs),
                    )
                )
            else:
                handle = fr.schemas.InputSource(port=parent_port[source.node.name])
            for port in target_ports:
                output_edges[
                    fr.schemas.OutputTarget(
                        port=_normalize_output_label(port, sorted_output)
                    )
                ] = handle

        ports = [p for _, p in sorted(zipped)]
        return fr.schemas.ForEachRecipe(
            inputs=_sorted_ports(node_name, G.predecessors(node_name)),
            outputs=sorted_output,
            body_node=fr.schemas.LabeledRecipe(label=body.name, recipe=body_recipe),
            input_edges=input_edges,
            output_edges=output_edges,
            nested_ports=ports if len(ports) == 1 else [],
            zipped_ports=ports if len(ports) > 1 else [],
        )

    def _process_node(node_name: Node) -> fr.schemas.RecipeDiscrimination:
        node_data = G.nodes[node_name]
        node_type = G.get_type(node_name)
        if "recipe_type" in node_data:
            node_type = node_data["recipe_type"]
            if node_type == "if":
                node_type = "if_else"
        if node_type == "constant":
            if "recipe_constant" in node_data:
                return fr.schemas.ConstantRecipe(
                    constant=node_data["recipe_constant"],
                    description=node_data.get("recipe_description"),
                )
            output_node = list(G.successors(node_name))
            assert (
                len(output_node) == 1
            ), f"Constant node {node_name} should have one output."
            return fr.schemas.ConstantRecipe(
                constant=G.nodes[output_node[0]]["constant_value"]
            )
        if node_type == "for_each":
            return _process_for_each(node_name)
        if node_type in ("if_else", "while"):
            return _process_control(node_name, node_type)
        func_obj = _get_function_from_dict(node_data.get("function"))
        if node_type == "workflow":
            sorted_input = _sorted_ports(node_name, G.predecessors(node_name))
            sorted_output = _sorted_ports(node_name, G.successors(node_name))
            if func_obj is None:
                base_recipe = None
            else:
                base_recipe = _flowrep_recipe_from_callable(
                    func_obj, node_type="workflow"
                )
            nodes: dict[str, fr.schemas.RecipeDiscrimination] = {}
            input_edges: fr.schemas.InputEdges = {}
            edges: fr.schemas.Edges = {}
            output_edges: fr.schemas.OutputEdges = {}

            # First collect all direct children
            direct_children: dict[str, Node] = {}
            for child_label in G.nodes:
                if isinstance(child_label, Node) and child_label.owner == node_name:
                    # Extract child short label correctly by removing owner prefix
                    direct_children[child_label.name] = child_label
                    nodes[child_label.name] = _process_node(child_label)

            def _is_child_io(node_id: IO | Node) -> bool:
                """Check if this is an IO of a direct child (and only direct child)."""
                if not isinstance(node_id, IO):
                    return False
                for child_label in direct_children.values():
                    if node_id.node == child_label:
                        return True
                return False

            for u, v in G.edges:
                u_is_child_io = _is_child_io(u)
                v_is_child_io = _is_child_io(v)

                if isinstance(u, Input) and isinstance(v, Input):
                    if u.node == node_name and v_is_child_io:
                        edges_key = fr.schemas.TargetHandle(
                            node=v.node.name, port=v.port
                        )
                        input_edges[edges_key] = fr.schemas.InputSource(port=u.port)
                elif isinstance(u, Output) and isinstance(v, Input):
                    if u_is_child_io and v_is_child_io:
                        u_port = _normalize_output_label(
                            u.port, nodes[u.node.name].outputs
                        )
                        edges_key = fr.schemas.TargetHandle(
                            node=v.node.name, port=v.port
                        )
                        edges[edges_key] = fr.schemas.SourceHandle(
                            node=u.node.name, port=u_port
                        )
                elif (
                    isinstance(u, Output)
                    and isinstance(v, Output)
                    and u != v
                    and u_is_child_io
                    and v.node == node_name
                ):
                    u_port = _normalize_output_label(u.port, nodes[u.node.name].outputs)
                    v_port = _normalize_output_label(v.port, sorted_output)
                    output_edges[fr.schemas.OutputTarget(port=v_port)] = (
                        fr.schemas.SourceHandle(node=u.node.name, port=u_port)
                    )
                elif (
                    isinstance(u, Input)
                    and u.node == node_name
                    and isinstance(v, Output)
                    and v.node == node_name
                ):
                    v_port = _normalize_output_label(v.port, sorted_output)
                    output_edges[fr.schemas.OutputTarget(port=v_port)] = (
                        fr.schemas.InputSource(port=u.port)
                    )
            return fr.schemas.WorkflowRecipe(
                inputs=sorted_input,
                outputs=sorted_output,
                nodes=nodes,
                input_edges=input_edges,
                edges=edges,
                output_edges=output_edges,
                reference=base_recipe.reference if base_recipe else None,
                description=node_data.get(
                    "recipe_description",
                    base_recipe.description if base_recipe else None,
                ),
            )
        if node_type == "atomic":
            atomic = _flowrep_recipe_from_callable(func_obj, node_type="atomic")
            if "recipe_description" in node_data:
                atomic = atomic.model_copy(
                    update={"description": node_data["recipe_description"]}
                )
            return atomic
        raise TypeError(f"Unsupported workflow node type: {node_type!r}")

    root_node = Node(G.name)
    recipe = _process_node(root_node)
    if not isinstance(recipe, fr.schemas.WorkflowRecipe):
        raise TypeError(
            f"Root node {root_node!r} must be a workflow, got {type(recipe).__name__!r}."
        )
    return recipe


def _get_restriction(
    subj: str, pred: URIRef, obj: str, r_type: URIRef = OWL.someValuesFrom
) -> str:
    b_node = "?b_" + hashlib.sha256((subj + obj).encode("utf-8")).hexdigest()[:8]
    return f"""{subj} <{RDFS.subClassOf}> {b_node} .
    {b_node} a <{OWL.Restriction}> .
    {b_node} <{OWL.onProperty}> <{pred}> .
    {b_node} <{r_type}> {obj} ."""


def _get_connection_query(
    subj: URIRef, pred: URIRef, obj: URIRef, r_type: URIRef = OWL.someValuesFrom
) -> str:
    return f"""SELECT ?s ?o WHERE {{
    ?s <{RDFS.subClassOf}> <{subj}> .
    ?o <{RDFS.subClassOf}> <{obj}> .
    {_get_restriction("?s", pred, "?o", r_type=r_type)}
    }}"""


def _identifier(graph: Graph, node: URIRef) -> str:
    local_identifier = graph.value(node, SNS.local_identifier)
    if local_identifier is not None:
        return cast(Literal, local_identifier).toPython()
    label = graph.value(node, RDFS.label)
    if label is not None:
        return cast(Literal, label).toPython()
    return str(node)


def _label(graph: Graph, node: URIRef) -> str:
    label = graph.value(node, RDFS.label)
    if label is not None:
        return cast(Literal, label).toPython()
    return _identifier(graph, node)


def _node_functions(graph: Graph) -> dict[URIRef, URIRef]:
    query = f"""SELECT ?node ?function WHERE {{
        ?node <{RDFS.subClassOf}> <{SNS.workflow_node}> .
        ?node <{RDFS.subClassOf}> ?bnode .
        ?bnode a <{OWL.Restriction}> .
        ?bnode <{OWL.hasValue}> ?function .
        ?bnode <{OWL.onProperty}> <{SNS.concretizes}> .
    }}"""
    return dict(graph.query(query))


def _reorganize_output_edges(graph: nx.DiGraph, node: URIRef, position: dict[Any, int]):
    io_dict: dict[URIRef, URIRef] = {}
    for n in graph.predecessors(node):
        pred = list(graph.predecessors(n))
        assert len(pred) == 1 and pred[0] not in io_dict, f"{pred}, {n}"
        io_dict[pred[0]] = n
    keys = sorted(io_dict.keys(), key=lambda item: position[item])[::-1]
    nodes = [io_dict[k] for k in keys]
    for n in nodes[:-1]:
        graph.remove_edge(n, node)
    graph.add_edges_from(itertools.pairwise(nodes))


def _reorganize_input_edges(graph: nx.DiGraph, node: URIRef, position: dict[Any, int]):
    io_dict: dict[URIRef, URIRef] = {}
    for n in graph.successors(node):
        succ = list(graph.successors(n))
        assert len(succ) == 1 and succ[0] not in io_dict, succ
        io_dict[succ[0]] = n
    node_keys = sorted(io_dict.keys(), key=lambda item: position[item])
    for i, key_one in enumerate(node_keys):
        for key_two in node_keys[i + 1 :]:
            if (key_one, key_two) in graph.edges:
                graph.remove_edge(node, io_dict[key_two])
                graph.add_edge(io_dict[key_one], io_dict[key_two])


def _reconnect_io(graph: nx.DiGraph, node: URIRef):
    outputs = list(graph.predecessors(node))
    inputs = list(graph.successors(node))
    assert len(inputs) > 0 and len(outputs) == 1
    for inp in inputs:
        graph.add_edge(outputs[0], inp)


def _uri_to_node_names(graph: Graph):
    node_graph = nx.DiGraph()
    for parent, child in graph.query(  # type: ignore[misc]
        _get_connection_query(SNS.workflow_node, SNS.has_part, SNS.workflow_node)
    ):
        node_graph.add_edge(parent, child)
    node_graph.add_edges_from(graph.subject_objects(SNS.has_possible_part))

    node_dict: dict[URIRef, Node] = {}
    for parent in nx.topological_sort(node_graph):
        parent_name = cast(
            Literal, graph.value(parent, SNS.local_identifier)
        ).toPython()
        node_dict[parent] = node_dict.get(parent, Node(parent_name))
        for child in node_graph.successors(parent):
            assert child not in node_dict
            child_name = cast(
                Literal, graph.value(child, SNS.local_identifier)
            ).toPython()
            node_dict[child] = Node(child_name, owner=node_dict[parent])
    return node_dict


def _uri_to_node_and_io_names(
    graph: Graph, uri_to_node: dict[URIRef, Node], G: nx.DiGraph
) -> dict[URIRef, Node | IO]:
    io_dict: dict[URIRef, IO] = {}
    for uri, node in uri_to_node.items():
        for out in G.successors(uri):
            if out in uri_to_node:  # node; not an IO
                continue
            arg = graph.value(out, SNS.local_identifier)
            io_dict[out] = Output(port=arg.toPython(), node=node)
        for inp in G.predecessors(uri):
            if inp in uri_to_node:  # node; not an IO
                continue
            arg = graph.value(inp, SNS.local_identifier)
            io_dict[inp] = Input(port=arg.toPython(), node=node)
    return io_dict | uri_to_node


def _build_workflow_graph(graph: Graph) -> nx.DiGraph:

    workflow_graph = nx.DiGraph()

    for node, io_node in graph.query(  # type: ignore[misc]
        _get_connection_query(SNS.workflow_node, SNS.has_part, SNS.input_assignment)
    ):
        workflow_graph.add_edge(io_node, node)

    for node, io_node in graph.query(  # type: ignore[misc]
        _get_connection_query(SNS.workflow_node, SNS.has_part, SNS.output_assignment)
    ):
        workflow_graph.add_edge(node, io_node)

    for out_assignment, data_node in graph.query(  # type: ignore[misc]
        _get_connection_query(
            SNS.output_assignment, SNS.has_participant, SNS.value_specification
        )
    ):
        workflow_graph.add_edge(out_assignment, data_node)

    for in_assignment, data_node in graph.query(  # type: ignore[misc]
        _get_connection_query(
            SNS.input_assignment, SNS.has_participant, SNS.value_specification
        )
    ):
        workflow_graph.add_edge(data_node, in_assignment)

    # This is only needed to correctly identify input - input and
    # output - output edges in the workflow graph.
    for parent_node, child_node in graph.query(  # type: ignore[misc]
        _get_connection_query(SNS.workflow_node, SNS.has_part, SNS.workflow_node)
    ):
        workflow_graph.add_edge(parent_node, child_node)
    workflow_graph.add_edges_from(graph.subject_objects(SNS.has_possible_part))
    return workflow_graph


def _append_metadata_to_graph(graph: Graph, workflow_graph: nx.DiGraph) -> None:
    node_to_f = _node_functions(graph)
    for node in workflow_graph.nodes:
        if node not in node_to_f:
            continue
        f_meta = _graph_to_function(graph, node_to_f[node])
        workflow_graph.nodes[node]["function"] = f_meta["data"]
        input_args = {ent.pop("arg"): ent for ent in f_meta["input_args"]}
        output_args = {ent.pop("arg"): ent for ent in f_meta["output_args"]}
        for inp_node in workflow_graph.predecessors(node):
            if a := graph.value(inp_node, SNS.local_identifier):
                if a.toPython() not in input_args:
                    continue
                for key, value in input_args[a.toPython()].items():
                    workflow_graph.nodes[inp_node][key] = value
        for out_node in workflow_graph.successors(node):
            if a := graph.value(out_node, SNS.local_identifier):
                if a.toPython() not in output_args:
                    continue
                for key, value in output_args[a.toPython()].items():
                    workflow_graph.nodes[out_node][key] = value


def _materialize_node_types(graph: Graph) -> Graph:
    """Make nodes of the placeholder types explicit subclasses of workflow_node."""
    graph = copy.copy(graph)
    for cls in _NODE_TYPE_CLASSES.values():
        for node in list(graph.subjects(RDFS.subClassOf, cls)):
            graph.add((node, RDFS.subClassOf, SNS.workflow_node))
    return graph


def _append_loop_metadata_to_graph(graph: Graph, workflow_graph: nx.DiGraph) -> None:
    """
    Restore the node type of for-each, distributor and collector nodes, the
    and the port positions of nodes which have
    no function metadata.
    """
    for node in workflow_graph.nodes:
        for node_type, cls in _NODE_TYPE_CLASSES.items():
            if (node, RDFS.subClassOf, cls) in graph:
                workflow_graph.nodes[node]["type"] = node_type
        for key, prop in (
            ("recipe_label", SNS.recipe_label),
            ("recipe_type", SNS.recipe_type),
            ("recipe_port", SNS.recipe_port),
            ("recipe_description", SNS.recipe_description),
            ("recipe_structure", SNS.recipe_structure),
            ("condition_output", SNS.condition_output),
        ):
            value = graph.value(node, prop)
            if value is not None:
                workflow_graph.nodes[node][key] = value.toPython()
        constant = graph.value(node, SNS.recipe_constant)
        if isinstance(constant, Literal):
            workflow_graph.nodes[node]["recipe_constant"] = _literal_to_constant(
                constant
            )
        if "position" not in workflow_graph.nodes[node]:
            position = graph.value(node, SNS.parameter_position)
            if position is None:
                position = graph.value(node, SNS.has_parameter_position)
            if position is not None:
                workflow_graph.nodes[node]["position"] = position.toPython()


def _get_node_positions(workflow_graph: nx.DiGraph) -> dict[Node, int]:
    return {
        node: i
        for i, node in enumerate(nx.topological_sort(workflow_graph))
        if isinstance(node, Node)
    }


def _reorganize_workflow_graph(workflow_graph: nx.DiGraph) -> None:
    """
    Reorganize the workflow graph to ensure that data nodes are properly connected
    to their input and output assignments, and that the graph is in a suitable
    format for conversion to a flowrep WorkflowRecipe.

    Args:
        workflow_graph (nx.DiGraph): The workflow graph to reorganize.
    """
    position = _get_node_positions(workflow_graph)
    for node in tuple(workflow_graph.nodes):
        if not isinstance(node, URIRef):
            continue
        if len(list(workflow_graph.predecessors(node))) > 1:
            _reorganize_output_edges(workflow_graph, node, position)
        if len(list(workflow_graph.successors(node))) > 1:
            _reorganize_input_edges(workflow_graph, node, position)
        if all(
            len(list(direction(node))) > 0
            for direction in (workflow_graph.predecessors, workflow_graph.successors)
        ):
            _reconnect_io(workflow_graph, node)

    workflow_graph.remove_nodes_from(
        [node for node in workflow_graph.nodes if isinstance(node, URIRef)]
    )
    workflow_graph.remove_edges_from(
        [
            edge
            for edge in workflow_graph.edges
            if all(isinstance(node, Node) for node in edge)
        ]
    )
    workflow_graph.name = str(next(iter(position.keys())))


def _extract_constant_values_from_kg(
    rdf_graph: Graph,
    workflow_graph: nx.DiGraph,
    uri_to_node_and_io: dict[URIRef, Node | IO],
) -> None:
    """
    Extract constant values from the RDF knowledge graph and add them to
    input nodes in the workflow graph.

    This extracts constant values that are stored as OWL.hasValue restrictions
    on SNS.has_value in the data nodes.

    Args:
        rdf_graph (Graph): The RDF knowledge graph.
        workflow_graph (nx.DiGraph): The workflow graph to modify in-place.
    """
    from semantikon.ontology import _literal_to_constant

    # Query for all data nodes with hasValue restrictions on SNS.has_value
    query = f"""\
    PREFIX owl: <{OWL}>
    PREFIX rdfs: <{RDFS}>

    SELECT ?input_node ?value
    WHERE {{
        ?input_node rdfs:subClassOf <{SNS.input_assignment}> .
        ?i_rest a owl:Restriction .
        ?i_rest owl:onProperty <{SNS.has_participant}> .
        ?i_rest owl:someValuesFrom ?value_node .
        ?input_node rdfs:subClassOf ?i_rest .
        ?value_node rdfs:subClassOf <{SNS.value_specification}> .
        ?value_node rdfs:subClassOf ?v_rest .
        ?v_rest a owl:Restriction .
        ?v_rest owl:onProperty <{SNS.has_value}> .
        ?v_rest owl:hasValue ?value .
    }}"""

    for input_node, value_literal in rdf_graph.query(query):  # type: ignore[misc]
        inp = uri_to_node_and_io.get(input_node)  # type: ignore[arg-type]
        if inp not in workflow_graph:
            continue
        workflow_graph.nodes[inp]["constant_value"] = (
            _literal_to_constant(value_literal)
            if isinstance(value_literal, Literal)
            else value_literal
        )


def _reconstruct_constant_nodes(G: nx.DiGraph) -> None:
    """
    Reconstruct constant nodes in a workflow graph by finding input nodes with
    constant_value attributes and creating the appropriate constant node structure.

    This reverses the _remove_constant operation from flowrep_to_networkx.

    Args:
        G (nx.DiGraph): Workflow graph to modify in-place.
    """

    for node, data in tuple(G.nodes.data()):
        if not isinstance(node, Input) or "constant_value" not in data:
            continue

        for constant_index in itertools.count():
            const_node = Node(
                name=f"{fr.schemas.ConstantRecipe.std_label}_{constant_index}",
                owner=node.node.owner,
            )
            if const_node not in G:
                break

        const_output_name = Output(port="constant", node=const_node)

        # Create the constant node
        const_node_attrs = TNodeData(type="constant")
        G.add_node(const_node, **const_node_attrs.to_attrs())

        # Create the constant output node
        const_output_attrs = TOutputData(
            position=0,
            dtype=data.get("dtype", None),
            metadata={"constant_value": data["constant_value"]},
        )
        G.add_node(const_output_name, **const_output_attrs.to_attrs())

        # Record edges to add
        G.add_edge(const_node, const_output_name)
        G.add_edge(const_output_name, node)


def _ensure_workflow_name(
    uri_to_node: dict[URIRef, Node],
    wf_name: str | URIRef | None = None,
) -> URIRef:
    roots = {k: v for k, v in uri_to_node.items() if v.owner is None}
    if len(roots) == 0:
        raise ValueError(
            "No workflow nodes found in graph. Ensure T-box information is present "
            "(e.g. include_t_box=True in get_knowledge_graph)."
        )
    elif len(roots) == 1:
        if (
            wf_name is None
            or wf_name in roots
            or str(wf_name) in [str(v) for v in roots.values()]
        ):
            return next(iter(roots.keys()))
        raise ValueError(
            f"Unknown workflow {wf_name!r}. Available workflow:"
            + f" {list(roots.keys()) + list(roots.values())!r}"
        )
    else:
        if wf_name is None:
            wfs = sorted([str(r) for r in roots.values()])
            wfs = (
                sorted(roots.keys()) + wfs
                if len(wfs) == len(set(wfs))
                else sorted(roots.keys())
            )
            raise ValueError(
                "Graph contains multiple root workflows. Pass `workflow_name`"
                f" explicitly. Available workflows: {wfs}"
            )
        if c := [str(v) for v in roots.values()].count(str(wf_name)):
            if c > 1:
                raise ValueError(
                    f"Ambiguous workflow name {wf_name!r}. It matches {c} workflows."
                    f" Available workflows: {list(roots.keys()) + list(roots.values())!r}"
                )
            return next(k for k, v in roots.items() if str(v) == str(wf_name))
        elif wf_name in roots:
            return cast(URIRef, wf_name)
        else:
            raise ValueError(
                f"Unknown workflow {wf_name!r}. Available workflows:"
                + f" {list(roots.keys()) + list(roots.values())!r}"
            )


def _extract_workflow(
    workflow_graph: nx.DiGraph, workflow_name: str | URIRef
) -> nx.DiGraph:
    for node in nx.weakly_connected_components(workflow_graph):
        if workflow_name in node:
            return workflow_graph.subgraph(node)
    # In principle this error cannot be raised because it is already checked
    # in _ensure_workflow_name, but we keep it for safety.
    raise ValueError(f"Workflow {workflow_name!r} not found in the graph.")


def _rename_workflow(
    workflow_graph: nx.DiGraph,
    uri_to_node: dict[URIRef, Node],
    uri_to_node_and_io: dict[URIRef, Node | IO],
    graph: Graph,
) -> nx.DiGraph:
    return nx.relabel_nodes(workflow_graph, uri_to_node_and_io)


def _translate_to_semantikon_digraph(workflow_graph: nx.DiGraph) -> SemantikonDiGraph:
    """
    Translate a workflow graph to a SemantikonDiGraph.

    Args:
        workflow_graph (nx.DiGraph): Workflow graph to translate.

    Returns:
        SemantikonDiGraph: Translated SemantikonDiGraph.
    """
    semantikon_digraph = SemantikonDiGraph()
    for node, data in workflow_graph.nodes(data=True):
        semantikon_digraph.add_node(node, **data)
    for u, v, data in workflow_graph.edges(data=True):
        semantikon_digraph.add_edge(u, v, **data)
    semantikon_digraph.name = workflow_graph.name
    return semantikon_digraph


def _kg2digraph(
    graph: Graph, workflow_name: str | URIRef | None = None
) -> SemantikonDiGraph:
    graph = _materialize_node_types(graph)
    uri_to_node = _uri_to_node_names(graph)
    all_workflow_graph = _build_workflow_graph(graph)
    workflow_name = _ensure_workflow_name(uri_to_node, workflow_name)
    workflow_graph = _extract_workflow(all_workflow_graph, workflow_name)
    _append_metadata_to_graph(graph, workflow_graph)
    _append_loop_metadata_to_graph(graph, workflow_graph)
    for node, data in workflow_graph.nodes(data=True):
        if (
            data.get("type") in ("if_else", "while")
            or data.get("recipe_type") in ("if", "while")
        ) and not data.get("recipe_structure"):
            raise ValueError(
                f"Control-flow recipe metadata is missing for {node}; "
                "regenerate the knowledge graph with a version that records it."
            )
    uri_to_node = {
        uri: node for uri, node in uri_to_node.items() if uri in workflow_graph
    }
    uri_to_node_and_io = _uri_to_node_and_io_names(graph, uri_to_node, workflow_graph)
    renamed_workflow_graph = _rename_workflow(
        workflow_graph, uri_to_node, uri_to_node_and_io, graph
    )
    has_control = any(
        data.get("recipe_structure") for _, data in workflow_graph.nodes(data=True)
    )
    if has_control:
        if (SNS.recipe_connection, RDF.type, OWL.AnnotationProperty) not in graph:
            raise ValueError("Control-flow recipe connection metadata is missing.")
        renamed_workflow_graph.remove_nodes_from(
            node for node in list(renamed_workflow_graph) if isinstance(node, URIRef)
        )
        renamed_workflow_graph.remove_edges_from(
            (u, v)
            for u, v in list(renamed_workflow_graph.edges)
            if isinstance(u, Node) and isinstance(v, Node)
        )
        renamed_workflow_graph.name = str(uri_to_node[workflow_name])
        for target_uri, source_uri in graph.subject_objects(SNS.recipe_connection):
            if target_uri not in workflow_graph:
                continue
            if not isinstance(target_uri, URIRef) or not isinstance(source_uri, URIRef):
                raise TypeError("Control-flow connections must reference port IRIs.")
            target = uri_to_node_and_io.get(target_uri)
            source = uri_to_node_and_io.get(source_uri)
            if target is None or source is None:
                raise ValueError(
                    f"Unknown recipe connection {source_uri!r} to {target_uri!r}."
                )
            if not isinstance(target, IO) or not isinstance(source, IO):
                raise TypeError("Recipe connections must reference ports.")
            renamed_workflow_graph.add_edge(source, target)
    else:
        _reorganize_workflow_graph(renamed_workflow_graph)
    for target_uri, head in graph.subject_objects(SNS.recipe_sources):
        if target_uri not in workflow_graph:
            continue
        if not isinstance(target_uri, URIRef):
            raise TypeError(f"Invalid control-flow target {target_uri!r}.")
        target = uri_to_node_and_io.get(target_uri)
        if target not in renamed_workflow_graph:
            raise ValueError(f"Unknown control-flow target {target_uri!r}.")
        for position, source_uri in enumerate(Collection(graph, head)):
            if not isinstance(source_uri, URIRef):
                raise TypeError(f"Invalid control-flow source {source_uri!r}.")
            source = uri_to_node_and_io.get(source_uri)
            if source_uri not in workflow_graph or source not in renamed_workflow_graph:
                raise ValueError(f"Unknown control-flow source {source_uri!r}.")
            if not renamed_workflow_graph.has_edge(source, target):
                raise ValueError(
                    f"Missing recipe connection {source_uri!r} to {target_uri!r}."
                )
            renamed_workflow_graph.add_edge(source, target, recipe_order=position)
    _extract_constant_values_from_kg(graph, renamed_workflow_graph, uri_to_node_and_io)
    _reconstruct_constant_nodes(renamed_workflow_graph)
    semantikon_digraph = _translate_to_semantikon_digraph(renamed_workflow_graph)
    return semantikon_digraph


def kg2recipe(
    graph: Graph, workflow_name: str | URIRef | None = None
) -> fr.schemas.WorkflowRecipe:
    """
    Translate a Semantikon knowledge graph workflow back to flowrep ``WorkflowRecipe``.

    Control-flow graphs require the recipe annotations emitted by current
    versions of ``get_knowledge_graph``; older graphs must be regenerated.

    Args:
        graph (Graph): RDF graph generated by ``semantikon.get_knowledge_graph``.
        workflow_name (str | URIRef | None): Optional root workflow identifier. Can be:
            - String: Local identifier label of the workflow
            - URIRef: Direct URIRef to the workflow
            - None: Required only when the graph contains a single root workflow.

    Returns:
        fr.schemas.WorkflowRecipe: Flowrep workflow recipe.
    """
    selected_workflow = _kg2digraph(graph, workflow_name=workflow_name)
    return _networkx_to_flowrep(selected_workflow)
