from __future__ import annotations

import copy
import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, TypeAlias, cast

import bagofholding
import flowrep as fr
from owlrl import DeductiveClosure, RDFS_Semantics
from pyshacl import validate
from rdflib import OWL, RDF, RDFS, BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import SH
from rdflib.term import IdentifiedNode

from semantikon.converter import (
    get_function_dict,
    meta_to_dict,
    parse_input_args,
    parse_output_args,
)
from semantikon.flowrep_to_networkx import (
    AIO,
    AInput,
    AOutput,
    SemantikonDiGraph,
    SemantikonInstanceGraph,
    SemantikonRecipeGraph,
    _get_graph_hash,
    serialize_instance_to_networkx,
)
from semantikon.graph_nodes import IO, Input, Node, Output
from semantikon.metadata import SemantikonURI
from semantikon.qudt import UnitsDict

IAO: Namespace = Namespace("http://purl.obolibrary.org/obo/IAO_")
NFDI: Namespace = Namespace("https://nfdi.fiz-karlsruhe.de/ontology/NFDI_")
QUDT: Namespace = Namespace("http://qudt.org/schema/qudt/")
RO: Namespace = Namespace("http://purl.obolibrary.org/obo/RO_")
BFO: Namespace = Namespace("http://purl.obolibrary.org/obo/BFO_")
EDAM: Namespace = Namespace("http://edamontology.org/")
OBI: Namespace = Namespace("http://purl.obolibrary.org/obo/OBI_")
PMD: Namespace = Namespace("https://w3id.org/pmd/co/PMD_")
SCHEMA: Namespace = Namespace("http://schema.org/")
STATO: Namespace = Namespace("http://purl.obolibrary.org/obo/STATO_")
BASE: Namespace = Namespace("http://pyiron.org/ontology/")


@dataclass(frozen=True)
class SNS:
    has_part: URIRef = BFO["0000051"]
    part_of: URIRef = BFO["0000050"]
    has_participant: URIRef = RO["0000057"]
    concretizes: URIRef = RO["0000059"]
    input_assignment: URIRef = PMD["0000066"]
    executes: URIRef = STATO["0000102"]
    output_assignment: URIRef = PMD["0000067"]
    precedes: URIRef = BFO["0000063"]
    workflow_node: URIRef = PMD["0000011"]
    continuant: URIRef = BFO["0000002"]
    value_specification: URIRef = OBI["0001933"]
    specifies_value_of: URIRef = OBI["0001927"]
    derives_from: URIRef = RO["0001000"]
    workflow_function: URIRef = PMD["0000010"]
    textual_entity: URIRef = IAO["0000300"]
    denoted_by: URIRef = IAO["0000235"]
    identifier: URIRef = IAO["0020000"]
    is_about: URIRef = IAO["0000136"]
    input_specification: URIRef = PMD["0000014"]
    output_specification: URIRef = PMD["0000015"]
    has_parameter_position: URIRef = PMD["0001857"]
    has_default_literal_value: URIRef = PMD["0001877"]
    has_constraint: URIRef = BASE["has_constraint"]
    has_value: URIRef = PMD["0000006"]
    has_url: URIRef = NFDI["0001008"]
    hdf5: URIRef = EDAM["format_3590"]
    version_number: URIRef = IAO["0000129"]
    import_path: URIRef = PMD["0000101"]
    function_name: URIRef = PMD["0000100"]
    file_data_item: URIRef = NFDI["0000027"]
    local_identifier: URIRef = PMD["0000128"]
    for_each_node: URIRef = PMD["0000160"]
    distributor_node: URIRef = PMD["0000161"]
    collector_node: URIRef = PMD["0000162"]
    if_else_node: URIRef = BASE["IfElseNode"]
    condition_node: URIRef = BASE["ConditionNode"]
    if_node: URIRef = BASE["IfNode"]
    else_node: URIRef = BASE["ElseNode"]
    while_node: URIRef = BASE["WhileNode"]
    body_node: URIRef = BASE["BodyNode"]
    has_possible_part: URIRef = BASE["hasPossiblePart"]
    parameter_position: URIRef = BASE["parameterPosition"]
    recipe_label: URIRef = BASE["recipeLabel"]
    recipe_type: URIRef = BASE["recipeType"]
    recipe_port: URIRef = BASE["recipePort"]
    recipe_description: URIRef = BASE["recipeDescription"]
    recipe_constant: URIRef = BASE["recipeConstant"]
    recipe_structure: URIRef = BASE["recipeStructure"]
    condition_output: URIRef = BASE["conditionOutput"]
    recipe_sources: URIRef = BASE["recipeSources"]
    recipe_connection: URIRef = BASE["recipeConnection"]


_NODE_TYPE_CLASSES: dict[str, URIRef] = {
    "for_each": SNS.for_each_node,
    "distributor": SNS.distributor_node,
    "collector": SNS.collector_node,
    "if_else": SNS.if_else_node,
    "while": SNS.while_node,
    "condition": SNS.condition_node,
    "if": SNS.if_node,
    "else": SNS.else_node,
    "body": SNS.body_node,
}

ud = UnitsDict()

TripleList: TypeAlias = list[
    tuple[IdentifiedNode | str | None, URIRef, IdentifiedNode | str | None]
]


RestrictionTuple: TypeAlias = tuple[tuple[URIRef, URIRef], ...]


def _constant_to_literal(value: fr.schemas.JSONABLE) -> Literal:
    """
    Represent a flowrep constant as an RDF literal.

    Scalars become typed literals, so they stay queryable as numbers, booleans
    and strings. ``None`` and containers have no XSD counterpart -- and rdflib
    silently degrades them to their ``repr`` on serialization -- so they are
    written as ``rdf:JSON``. flowrep guarantees constants are JSONable, so this
    covers every legal value.
    """
    if value is None or isinstance(value, (list, dict)):
        return Literal(json.dumps(value), datatype=RDF.JSON)
    return Literal(value)


def _literal_to_constant(literal: Literal) -> Any:
    """Invert :func:`_constant_to_literal`."""
    if literal.datatype == RDF.JSON:
        return json.loads(str(literal))
    return literal.toPython()


def _units_to_uri(units: str | URIRef) -> URIRef:
    if isinstance(units, URIRef):
        return units
    key = ud[units]
    if key is not None:
        assert isinstance(key, URIRef)
        return key
    return URIRef(units)


def _inherit_properties(graph: Graph, n_max: int = 1000):
    query = f"""\
    PREFIX rdfs: <{RDFS}>
    PREFIX rdf: <{RDF}>
    PREFIX owl: <{OWL}>
    PREFIX ro: <{RO}>
    PREFIX pmdco: <{PMD}>
    PREFIX obi: <{OBI}>
    PREFIX sns: <{BASE}>
    INSERT {{
        ?subject ?p ?o .
    }}
    WHERE {{
        ?subject ro:0001000 ?target .
        ?target ?p ?o .
        FILTER(?p != ro:0001000)
        FILTER(?p != rdfs:label)
        FILTER(?p != pmdco:0000128)
        FILTER(?p != pmdco:0000006)
        FILTER(?p != rdf:type)
        FILTER(?p != owl:sameAs)
        FILTER(?p != obi:0001927)
        FILTER(?p != sns:cancels)
        FILTER NOT EXISTS {{
            ?subject sns:cancels ?cancellation .
            ?cancellation rdf:predicate ?p ; rdf:object ?cancelled .
            FILTER(?o = ?cancelled || EXISTS {{ ?o rdf:type ?cancelled }})
        }}
    }}
    """
    n = 0
    for _ in range(n_max):
        graph.update(query)
        if len(graph) == n:
            break
        n = len(graph)


def _extract_shacl_shapes(input_graph: Graph) -> Graph:
    """
    Extract all SHACL NodeShapes and the full subgraph of constraints
    reachable from them.
    """
    output_graph = _get_bound_graph()
    visited = set()

    def copy_subgraph(node):
        if node in visited:
            return
        visited.add(node)

        for p, o in input_graph.predicate_objects(node):
            output_graph.add((node, p, o))
            # Recurse into blank nodes and referenced shapes
            if isinstance(o, BNode) or (isinstance(o, URIRef) and o.startswith(SH)):
                copy_subgraph(o)

    for shape in input_graph.subjects(RDF.type, SH.NodeShape):
        copy_subgraph(shape)

    return output_graph


def validate_values(
    graph: Graph | dict | fr.schemas.DagData | fr.schemas.WorkflowRecipe,
    run_reasoner: bool = True,
    copy_graph: bool = True,
    strict_typing: bool = True,
) -> tuple:
    """
    Validate if all values required by restrictions are present in the graph

    Args:
        graph (Graph|dict |fr.schemas.DagData|fr.schemas.WorkflowRecipe): input RDF graph, or
            something coercible to one via ``get_knowledge_graph``.
        run_reasoner (bool): if True, run OWL RL reasoner before validation
        copy_graph (bool): if True, work on a copy of the graph. When the graph
            is not copied and reasoner is run, the input graph is modified by
            inferred triples.
        strict_typing (bool): if True, enforce strict typing, i.e. if the
            URI/units of the input of a node are defined, the output of the
            preceding node must have the same URI/units

    Returns:
        (tuple): validation result and message from pyshacl
    """
    if not isinstance(graph, Graph):
        graph = get_knowledge_graph(graph)

    g = copy.deepcopy(graph) if copy_graph and run_reasoner else graph
    excluded = []
    if not strict_typing:
        excluded = _get_undefined_connections(g, "qudt:hasUnit")
        excluded.extend(_get_undefined_connections(g, "obi:0001927"))
    shacl = owl_restrictions_to_shacl(g, excluded_nodes=excluded)
    shacl += _extract_shacl_shapes(g)
    if run_reasoner:
        DeductiveClosure(RDFS_Semantics).expand(g)
        _inherit_properties(g)
    return validate(g, shacl_graph=shacl)


def _get_bound_graph(*args, **kwargs):
    graph = Graph(*args, **kwargs)
    graph.bind("qudt", str(QUDT))
    graph.bind("unit", "http://qudt.org/vocab/unit/")
    graph.bind("sns", str(BASE))
    graph.bind("iao", str(IAO))
    graph.bind("bfo", str(BFO))
    graph.bind("obi", str(OBI))
    graph.bind("ro", str(RO))
    graph.bind("pmdco", str(PMD))
    graph.bind("schema", str(SCHEMA))
    graph.bind("stato", str(STATO))
    graph.bind("nfdi", str(NFDI))
    graph.bind("edam", str(EDAM))
    return graph


def _import_pmdco(pmdco_uri: str) -> Graph:
    g = Graph()
    bnode = BNode("import_pmdco")
    g.add((bnode, RDF.type, OWL.Ontology))
    g.add(
        (
            bnode,
            OWL.imports,
            URIRef(pmdco_uri),
        )
    )
    return g


def _remove_data(graph: Graph) -> Graph:
    graph.update("""DELETE {
            ?data_node pmdco:0000006 ?value .
        }
        WHERE {
            ?data_node pmdco:0000006 ?value .
            ?data_node iao:0000235 ?hash_node .
            ?hash_node a iao:0020000 .
            ?hash_node pmdco:0000006 ?hash .
        }
    """)
    return graph


def _check_consistency_of_digraph(G: SemantikonDiGraph):
    for node, data in G.nodes.data():
        if "cancels" in data and "derived_from" not in data:
            raise ValueError("'cancels' requires 'derived_from' on the same output.")
        if "derived_from" not in data:
            continue
        expected_input = Input(
            node=node.node, port=data["derived_from"].replace("inputs.", "")
        )
        if expected_input not in G.nodes:
            raise ValueError(
                f"Node '{node}' is derived from '{data['derived_from']}' but"
                f" expected input '{expected_input}' not found in the graph."
            )
        if "uri" not in data and "uri" in G.nodes[expected_input]:
            warnings.warn(
                f"Node '{node}' is derived from '{data['derived_from']}' which"
                " has a URI defined, but the node itself does not have a URI."
                f" '{node}' remains without a URI.",
                UserWarning,
            )


def get_knowledge_graph(
    wf_dict: dict | fr.schemas.DagData | fr.schemas.WorkflowRecipe,
    include_t_box: bool = True,
    include_a_box: bool = True,
    hash_data: bool = True,
    remove_data: bool = False,
    extract_dataclasses: bool = False,
    prefix: str | None = None,
    store_data: bool = False,
    file_name: str | None = None,
    pmdco_uri: str = "https://w3id.org/pmd/co/3.1.1",
) -> Graph:
    """
    Generate RDF graph from workflow information

    Conditional and loop parts are linked to their recipe class with the
    ``hasPossiblePart`` annotation rather than an existential ``has_part``
    restriction. Executed parts are linked to their instance with ``has_part``.

    Args:
        wf_dict (fr.schemas.DagData|fr.schemas.WorkflowRecipe): ``flowrep``
            object containing workflow information. Passing a ``dict`` is
            deprecated and will be removed in a future version.
        include_t_box (bool): if True, include T-Box information
        include_a_box (bool): if True, include A-Box information
        hash_data (bool): if True, compute and include hash values for data nodes
        remove_data (bool): if True, remove data values after hashing
        extract_dataclasses (bool): if True, extract dataclass information into the graph
        prefix (str | None): prefix to use for the workflow namespace.
            If None, a hash-based prefix is generated.

    Returns:
        (rdflib.Graph): graph containing workflow information
    """
    G = serialize_instance_to_networkx(wf_dict, hash_data=hash_data, prefix=prefix)
    return _get_knowledge_graph_from_digraph(
        G,
        include_t_box=include_t_box,
        include_a_box=include_a_box,
        remove_data=remove_data,
        extract_dataclasses=extract_dataclasses,
        store_data=store_data,
        file_name=file_name,
        pmdco_uri=pmdco_uri,
    )


def _get_knowledge_graph_from_digraph(
    G: SemantikonInstanceGraph,
    include_t_box: bool = True,
    include_a_box: bool = True,
    remove_data: bool = False,
    extract_dataclasses: bool = False,
    store_data: bool = False,
    file_name: str | None = None,
    pmdco_uri: str = "https://w3id.org/pmd/co/3.0.0",
) -> Graph:
    _check_consistency_of_digraph(G.recipe_graph)
    graph = _get_bound_graph()
    graph += _import_pmdco(pmdco_uri=pmdco_uri)
    if include_t_box:
        graph += _nx_to_kg(G.recipe_graph, t_box=True)
    if include_a_box:
        graph += _nx_to_kg(G, t_box=False)
    if extract_dataclasses:
        graph += extract_dataclass(
            graph=graph, include_t_box=include_t_box, include_a_box=include_a_box
        )
    if store_data:
        if file_name is not None and not file_name.endswith(".h5"):
            file_name += ".h5"
        _store_data(
            graph, file_name=file_name if file_name else f"{_get_graph_hash(G)}.h5"
        )
    if remove_data:
        graph = _remove_data(graph)
    return graph


def _store_data(graph: Graph, file_name: str | Path):
    query = """SELECT DISTINCT ?data_node ?hash ?value WHERE {
        ?data_node pmdco:0000006 ?value .
        ?data_node iao:0000235 ?hash_node .
        ?hash_node a iao:0020000 .
        ?hash_node pmdco:0000006 ?hash .
    }"""
    file_path = str(Path(file_name).absolute().as_uri())
    file_path_id = sha256(file_path.encode("utf-8")).hexdigest()
    file_data_item = BNode(f"file_{file_path_id}")
    data_dict = {}
    for row in graph.query(query):
        assert not isinstance(row, bool)
        assert isinstance(row[1], Literal) and isinstance(row[2], Literal)
        data_dict[row[1].toPython()] = row[2].toPython()
        if (file_data_item, RDF.type, SNS.file_data_item) not in graph:
            graph.add((file_data_item, RDF.type, SNS.file_data_item))
            graph.add((file_data_item, SNS.has_url, Literal(file_path)))
            data_format_spec = BNode(f"filefmt_{file_path_id}")
            graph.add((file_data_item, SNS.has_part, data_format_spec))
            graph.add((data_format_spec, RDF.type, SNS.hdf5))
        file_part_id = sha256(str(row[0]).encode("utf-8")).hexdigest()
        file_part = BNode(f"filepart_{file_part_id}")
        graph.add((file_data_item, SNS.has_part, file_part))
        graph.add((file_part, SNS.has_url, Literal(f"object/{row[1]}")))
        graph.add((file_part, SNS.is_about, row[0]))
    bagofholding.H5Bag.save(data_dict, file_name)


def load_data(file_name: str, object_location: str | None = None) -> dict:
    bag = bagofholding.H5Bag(file_name)
    p = f"object/{object_location}" if object_location else "object"
    return bag.load(p)


def function_to_knowledge_graph(function: Callable) -> Graph:
    """
    Generate RDF graph from a Python function

    Converts a Python function into a knowledge graph representation using RDF.
    The graph includes information about the function's inputs, outputs, and metadata.

    Args:
        function (Callable): Python function to convert into a knowledge graph

    Returns:
        (rdflib.Graph): graph containing the function's semantic representation
    """
    output_args = parse_output_args(function)
    if not isinstance(output_args, tuple):
        output_args = (output_args,)
    input_args = []
    for arg, data in parse_input_args(function).items():
        input_args.append({"arg": arg} | data)
    data = get_function_dict(function)
    f_node = BASE["-".join([data["module"], data["qualname"], data["version"]])]
    return _function_to_graph(
        f_node,
        data=data,
        input_args=input_args,
        output_args=output_args,
        uri=data.get("uri"),
    )


def _function_to_graph(
    f_node: URIRef,
    data: dict,
    input_args: list[dict] | tuple[dict, ...],
    output_args: list[dict] | tuple[dict, ...],
    uri: URIRef | None = None,
) -> Graph:
    """
    Converts a function's metadata into an RDF graph representation.

    Args:
        f_node (URIRef): The URI reference for the function node.
        data (dict): A dictionary containing metadata about the function.
                     Expected keys:
                     - "qualname" (str): The qualified name of the function.
                     - "docstring" (str, optional): The docstring of the function.
        input_args (list[dict]): A list of dictionaries representing input arguments.
        output_args (list[dict]): A list of dictionaries representing output arguments.
        uri (URIRef | None, optional): The URI of the function, if available.

    Returns:
        Graph: An RDF graph representing the function and its metadata.
    """
    g = _get_bound_graph()
    g.add((f_node, RDF.type, SNS.workflow_function))
    f_name = BASE[data["qualname"] + "_function_name"]
    g.add((f_name, RDF.type, SNS.function_name))
    g.add((f_name, SNS.has_value, Literal(data["qualname"])))
    g.add((f_node, SNS.denoted_by, f_name))
    g.add(
        (
            f_name,
            RDFS.label,
            Literal(f"Function name '{data['qualname']}'"),
        )
    )
    if data.get("docstring", "") != "":
        docstring = URIRef(f_node + "_docstring")
        g.add((docstring, RDF.type, SNS.textual_entity))
        g.add((docstring, SNS.has_value, Literal(data["docstring"])))
        g.add((docstring, SNS.is_about, f_node))
    if uri is not None:
        assert isinstance(uri, URIRef)
        instance_iri = URIRef(f"{f_node}_instance")
        g.add((f_node, SNS.is_about, instance_iri))
        g.add((instance_iri, RDF.type, uri))
    if data.get("hash", "") != "":
        hash_bnode = URIRef(f_node + "_hash")
        g.add((f_node, SNS.denoted_by, hash_bnode))
        g.add((hash_bnode, RDF.type, SNS.identifier))
        g.add((hash_bnode, SNS.has_value, Literal(data["hash"])))
        g.add((hash_bnode, RDFS.label, Literal(f"{data['qualname']}_hash")))
    if data.get("module", "") != "":
        module = BASE[data["module"].replace(".", "_")]
        g.add((f_node, SNS.denoted_by, module))
        g.add((module, RDF.type, SNS.import_path))
        g.add((module, SNS.has_value, Literal(data["module"])))
    for io, io_args in zip(["input", "output"], [input_args, output_args]):
        for ii, arg in enumerate(io_args):
            if "label" in arg:
                arg_name = arg["label"]
            elif "arg" in arg:
                arg_name = arg["arg"]
            else:
                arg_name = f"output_{ii}"
            arg_node = URIRef(f"{f_node}_{io}_{arg_name}")
            if io == "input":
                g.add((arg_node, RDF.type, SNS.input_specification))
            else:
                g.add((arg_node, RDF.type, SNS.output_specification))
            g.add((arg_node, SNS.local_identifier, Literal(arg_name)))
            g.add((f_node, SNS.has_part, arg_node))
            g.add(
                (arg_node, SNS.has_parameter_position, Literal(arg.get("position", ii)))
            )
            if "default" in arg:
                g.add(
                    (arg_node, SNS.has_default_literal_value, Literal(arg["default"]))
                )
            if "uri" in arg:
                assert isinstance(arg["uri"], URIRef)
                uri_node = BNode(str(arg_node) + "_uri")
                g.add((uri_node, RDF.type, OWL.Restriction))
                g.add((uri_node, OWL.onProperty, SNS.is_about))
                g.add((uri_node, OWL.allValuesFrom, arg["uri"]))
                g.add((arg_node, RDF.type, uri_node))
            if "restrictions" in arg:
                g += _restrictions_to_triples(
                    arg["restrictions"],
                    data_node=arg_node,
                    predicate=SNS.has_constraint,
                )
    return g


def _graph_to_function(graph: Graph, f_node: URIRef) -> dict[str, Any]:
    """
    Extract function metadata from an RDF graph produced by ``_function_to_graph``.

    Args:
        graph (Graph): RDF graph containing function metadata.
        f_node (URIRef): Function node to extract.

    Returns:
        dict[str, Any]: Data payload compatible with ``_function_to_graph``.
    """

    from semantikon.kg_to_flowrep import _graph_to_function as _graph_to_function_impl

    return _graph_to_function_impl(graph, f_node)


def _wf_node_to_graph(
    node_name: Node,
    data: dict,
    G: SemantikonDiGraph,
    t_box: bool,
) -> Graph:
    g = _get_bound_graph()
    if "function" in data:
        f_node = BASE[data["function"]["identifier"].replace(".", "-")]
        if list(g.triples((f_node, None, None))) == [] and t_box:
            g += _function_to_graph(
                f_node,
                data["function"],
                input_args=[
                    {"arg": item.port} | G.nodes[item]
                    for item in G.predecessors(node_name)
                ],
                output_args=[
                    {"arg": item.port} | G.nodes[item]
                    for item in G.successors(node_name)
                ],
                uri=data.get("uri"),
            )
    if t_box:
        node = BASE[G.t_ns + node_name]
        for key, prop in (
            ("recipe_label", SNS.recipe_label),
            ("recipe_type", SNS.recipe_type),
            ("recipe_description", SNS.recipe_description),
            ("recipe_structure", SNS.recipe_structure),
            ("condition_output", SNS.condition_output),
        ):
            if key in data:
                g.add((prop, RDF.type, OWL.AnnotationProperty))
                g.add((node, prop, Literal(data[key])))
        if "recipe_constant" in data:
            g.add((SNS.recipe_constant, RDF.type, OWL.AnnotationProperty))
            g.add(
                (
                    node,
                    SNS.recipe_constant,
                    _constant_to_literal(data["recipe_constant"]),
                )
            )
        for io in [G.predecessors(node_name), G.successors(node_name)]:
            for item in io:
                g += _to_owl_restriction(
                    node,
                    SNS.has_part,
                    BASE[G.t_ns + item],
                )
        if data.get("type") in _NODE_TYPE_CLASSES:
            g.add((node, RDFS.subClassOf, _NODE_TYPE_CLASSES[data["type"]]))
        else:
            g.add((node, RDFS.subClassOf, SNS.workflow_node))
        if "function" in data:
            g += _to_owl_restriction(
                node,
                SNS.concretizes,
                f_node,
                restriction_type=OWL.hasValue,
            )
        g.add((node, RDFS.label, Literal(str(node_name))))
        g.add((node, SNS.local_identifier, Literal(node_name.name)))
        if node_name.owner:
            parent = BASE[G.t_ns + node_name.owner]
            if _is_conditional_part(G, node_name):
                g.add((SNS.has_possible_part, RDF.type, OWL.AnnotationProperty))
                g.add((parent, SNS.has_possible_part, node))
            else:
                g += _to_owl_restriction(parent, SNS.has_part, node)
    else:
        node = BASE[G.a_ns + node_name]
        g.add((node, RDF.type, BASE[G.t_ns + G.recipe_of(node_name)]))
        g.add((node, RDFS.label, Literal(G.a_ns_short + str(node_name))))
        for inp in G.predecessors(node_name):
            g.add((node, SNS.has_part, BASE[G.a_ns + inp]))
        for out in G.successors(node_name):
            g.add((node, SNS.has_part, BASE[G.a_ns + out]))
        if "function" in data:
            g.add((node, SNS.concretizes, f_node))
        if node_name.owner:
            g.add((BASE[G.a_ns + node_name.owner], SNS.has_part, node))
    return g


def _output_is_connected(io: Node | IO, G: SemantikonDiGraph) -> bool:
    candidate = list(G.successors(io))
    n_candidates = len(candidate)
    if n_candidates == 0:
        return False
    elif n_candidates == 1:
        if isinstance(candidate[0], Node):
            return True
        return _output_is_connected(candidate[0], G)
    elif n_candidates == 2 and _is_macro_input(io, G, tuple(candidate)):
        return _output_is_connected(candidate[0], G) and _output_is_connected(
            candidate[1], G
        )
    else:
        return any(_output_is_connected(c, G) for c in candidate)


def _is_macro_input(
    io: Node | IO, G: SemantikonDiGraph, candidates: tuple[Node | IO, Node | IO]
):
    return isinstance(io, (Input, AInput)) and (
        isinstance(candidates[0], Node)
        and isinstance(candidates[1], (Input, AInput))
        or isinstance(candidates[1], Node)
        and isinstance(candidates[0], (Input, AInput))
    )


def _input_is_connected(io: IO | Node, G: SemantikonDiGraph) -> bool:
    if G.get_data(io).get("same_as"):
        return True
    candidate = list(G.predecessors(io))
    n_predecessors = len(candidate)
    if n_predecessors == 0:
        return False
    elif n_predecessors == 1:
        if isinstance(candidate[0], Node):
            return True
        return _input_is_connected(candidate[0], G)
    elif n_predecessors == 2 and _is_macro_output(io, G, tuple(candidate)):
        return all(
            _input_is_connected(cc, G) for cc in candidate if not isinstance(cc, Node)
        )
    else:
        raise ValueError(f"Too many predecessors for {io}: {candidate}")


def _is_macro_output(
    io: IO | Node, G: SemantikonDiGraph, candidates: tuple[Node | IO, Node | IO]
):
    return isinstance(io, (Output, AOutput)) and (
        isinstance(candidates[0], Node)
        and isinstance(candidates[1], (Output, AOutput))
        or isinstance(candidates[1], Node)
        and isinstance(candidates[0], (Output, AOutput))
    )


def _detect_io_from_str(
    G: SemantikonRecipeGraph | SemantikonInstanceGraph, seeked_io: str, ref_io: IO
) -> str:
    assert seeked_io.startswith(("inputs", "outputs"))
    full_io: IO
    if isinstance(ref_io, AIO):
        if seeked_io.startswith("inputs"):
            full_io = AInput(
                node=ref_io.node,
                port=seeked_io.replace("inputs.", ""),
                counter=ref_io.counter,
            )
        else:
            full_io = AOutput(
                node=ref_io.node,
                port=seeked_io.replace("outputs.", ""),
                counter=ref_io.counter,
            )
    elif seeked_io.startswith("inputs"):
        full_io = Input(node=ref_io.node, port=seeked_io.replace("inputs.", ""))
    else:
        full_io = Output(node=ref_io.node, port=seeked_io.replace("outputs.", ""))
    if full_io not in G.nodes:
        raise ValueError(f"IO {seeked_io} not found in graph")
    if isinstance(G, SemantikonInstanceGraph):
        assert isinstance(full_io, AIO)
        return G._get_data_node(io=full_io)
    return G._get_data_node(io=full_io)


def _triple_node_to_rdf(
    term: URIRef | BNode | str | None,
    node_name: IO,
    data_node: URIRef,
    G: SemantikonDiGraph,
    t_box: bool,
) -> IdentifiedNode:
    if isinstance(term, SemantikonURI):
        return term.get_class() if t_box else term.get_instance()
    elif isinstance(term, (URIRef, BNode)):
        return term
    elif term == "self" or term is None:
        return data_node
    else:
        assert isinstance(term, str)
        io = _detect_io_from_str(G=G, seeked_io=term, ref_io=node_name)
        return BASE[G.t_ns + io] if t_box else BASE[G.a_ns + io]


def _translate_triples(
    triples: TripleList,
    node_name: IO,
    data_node: URIRef,
    G: SemantikonDiGraph,
    t_box: bool,
) -> Graph:
    g = _get_bound_graph()
    for triple in triples:
        if len(triple) == 2:
            s = data_node
            p, o = triple
        else:
            s, p, o = triple
        s_n = _triple_node_to_rdf(s, node_name, data_node, G, t_box)
        o_n = _triple_node_to_rdf(o, node_name, data_node, G, t_box)
        if t_box:
            assert isinstance(s_n, URIRef | None)
            assert isinstance(o_n, URIRef)
            g += _to_owl_restriction(s_n, p, o_n)
        else:
            g.add((s_n, p, o_n))
            for t in [s, o]:
                if isinstance(t, SemantikonURI):
                    g.add((t.get_instance(), RDF.type, t.get_class()))
    return g


def _restrictions_to_triples(
    restrictions: RestrictionTuple | tuple[RestrictionTuple, ...],
    data_node: URIRef,
    predicate: URIRef | None = None,
) -> Graph:
    """
    Converts restrictions into triples for OWL restrictions or SHACL constraints.

    Args:
        restrictions (RestrictionTuple): The restrictions to convert.
        data_node (URIRef): The node to which the restrictions apply.
        predicate (URIRef | None): The predicate to use for OWL restrictions
            (default: RDFS.subClassOf).

    Returns:
        Graph: An RDF graph containing the generated triples.
    """
    g = _get_bound_graph()
    assert isinstance(restrictions, tuple | list)
    assert isinstance(restrictions[0], tuple | list)
    if not isinstance(restrictions[0][0], tuple | list):
        restrictions = cast("tuple[RestrictionTuple, ...]", (restrictions,))

    for r_set in restrictions:
        # Determine whether the restriction is OWL or SHACL based on the predicates
        is_owl = any(r[0] == OWL.onProperty for r in r_set)
        is_shacl = any(r[0] == SH.path for r in r_set)

        assert (
            is_owl ^ is_shacl
        ), "Unable to determine whether the restrictions are OWL or SHACL."
        if is_owl:
            # Create an OWL Restriction
            if predicate is None:
                predicate = RDFS.subClassOf
            b_node = BNode("rest_" + sha256(str(r_set).encode("utf-8")).hexdigest())
            g.add((data_node, predicate, b_node))
            g.add((b_node, RDF.type, OWL.Restriction))
            for r in r_set:
                g.add((b_node, r[0], r[1]))
        elif is_shacl:
            # Create a SHACL NodeShape
            shape_node = BNode(
                "shape_" + sha256(str(r_set).encode("utf-8")).hexdigest()
            )
            if predicate == SNS.has_constraint:
                g.add((data_node, predicate, shape_node))
            else:
                g.add((shape_node, SH.targetClass, data_node))
            g.add((shape_node, RDF.type, SH.NodeShape))
            sh_property = BNode(str(shape_node) + "_property")
            g.add((shape_node, SH.property, sh_property))

            for r in r_set:
                g.add((sh_property, r[0], r[1]))

    return g


def _wf_input_to_graph(
    node_name: Input | AInput,
    data: dict,
    G: SemantikonDiGraph,
    t_box: bool,
) -> Graph:
    g = _get_bound_graph()
    units = data.get("units", data.get("unit"))
    if "derived_from" in data:
        raise ValueError(
            f"'derived_from' (defined for the argument '{node_name.port}') is not"
            " supported for inputs."
        )
    if t_box:
        data_node = BASE[G.t_ns + G._get_data_node(io=node_name)]
        if _input_is_connected(node_name, G) and not data.get("same_as"):
            out = list(G.predecessors(node_name))
            assert len(out) <= 1
            if len(out) == 1:
                assert isinstance(out[0], IO)
                if isinstance(out[0], Output):
                    g += _to_owl_restriction(
                        BASE[G.t_ns + out[0]], SNS.has_participant, data_node
                    )
        if units is not None:
            g += _to_owl_restriction(
                base_node=data_node,
                on_property=QUDT.hasUnit,
                target_class=_units_to_uri(units),
                restriction_type=OWL.hasValue,
            )
        if "uri" in data:
            g += _to_owl_restriction(
                data_node,
                SNS.specifies_value_of,
                data["uri"],
                restriction_type=OWL.allValuesFrom,
            )
        if "restrictions" in data:
            g += _restrictions_to_triples(data["restrictions"], data_node=data_node)
        if "constant_value" in data:
            g += _to_owl_restriction(
                base_node=data_node,
                on_property=SNS.has_value,
                target_class=_constant_to_literal(data["constant_value"]),
                restriction_type=OWL.hasValue,
            )
    else:
        data_node = BASE[G.a_ns + G._get_data_node(io=node_name)]
        if not _input_is_connected(node_name, G):
            if units is not None:
                g.add((data_node, QUDT.hasUnit, _units_to_uri(units)))
            if "uri" in data:
                bnode = URIRef(str(data_node) + "_uri")
                g.add((bnode, RDF.type, data["uri"]))
                g.add((data_node, SNS.specifies_value_of, bnode))
    g += _wf_io_to_graph(
        node_name=node_name,
        data=data,
        data_node=data_node,
        G=G,
        io_assignment=SNS.input_assignment,
        has_specified_io=SNS.has_participant,
        t_box=t_box,
    )
    if data.get("same_as"):
        g += _same_data_to_graph(node_name, G, t_box)
    return g


def _wf_output_to_graph(
    node_name: Output,
    data: dict,
    G: SemantikonDiGraph,
    t_box: bool,
) -> Graph:
    g = _get_bound_graph()
    if t_box:
        data_node = BASE[G.t_ns + G._get_data_node(io=node_name)]
        if not _output_is_connected(node_name, G):
            if "uri" in data:
                g += _to_owl_restriction(
                    data_node,
                    SNS.specifies_value_of,
                    data["uri"],
                    restriction_type=OWL.allValuesFrom,
                )
            units = data.get("units", data.get("unit"))
            if units is not None:
                g += _to_owl_restriction(
                    base_node=data_node,
                    on_property=QUDT.hasUnit,
                    target_class=_units_to_uri(units),
                    restriction_type=OWL.hasValue,
                )
    else:
        data_node = BASE[G.a_ns + G._get_data_node(io=node_name)]
        units = data.get("units", data.get("unit"))
        if units is not None:
            g.add((data_node, QUDT.hasUnit, _units_to_uri(units)))
        if "uri" in data:
            instance = URIRef(str(data_node) + "_uri")
            g.add((instance, RDF.type, data["uri"]))
            g.add((data_node, SNS.specifies_value_of, instance))
    g += _wf_io_to_graph(
        node_name=node_name,
        data=data,
        data_node=data_node,
        G=G,
        io_assignment=SNS.output_assignment,
        has_specified_io=SNS.has_participant,
        t_box=t_box,
    )
    if data.get("same_as"):
        g += _same_data_to_graph(node_name, G, t_box)
    return g


def _to_owl_union(classes: list[URIRef]) -> tuple[BNode, Graph]:
    g = _get_bound_graph()
    key = sha256(str(classes).encode("utf-8")).hexdigest()
    head: URIRef | BNode = RDF.nil
    for i in reversed(range(len(classes))):
        item = BNode(f"{key}_{i}")
        g.add((item, RDF.first, classes[i]))
        g.add((item, RDF.rest, head))
        head = item
    union = BNode(f"union_{key}")
    g.add((union, RDF.type, OWL.Class))
    g.add((union, OWL.unionOf, head))
    return union, g


def _same_data_to_graph(
    node_name: IO,
    G: SemantikonDiGraph,
    t_box: bool,
) -> Graph:
    """
    The data of a port which comes from one of several sources (the output of a
    flow control node, or the input of a while node which is fed by the previous
    body) is the same as the data of the source. In the T-Box,
    its class is equivalent to the union of the classes of the sources; in the
    A-Box, it is the same individual as the data of the source which was used.
    """
    g = _get_bound_graph()
    sources = [p for p in G.predecessors(node_name) if isinstance(p, IO)]
    if t_box:
        data_node = BASE[G.t_ns + G._get_data_node(io=node_name)]
        classes = sorted({BASE[G.t_ns + G._get_data_node(io=p)] for p in sources})
        if len(classes) == 1:
            g.add((data_node, OWL.equivalentClass, classes[0]))
        elif len(classes) > 1:
            union, union_graph = _to_owl_union(classes)
            g += union_graph
            g.add((data_node, OWL.equivalentClass, union))
    else:
        data_node = BASE[G.a_ns + G._get_data_node(io=node_name)]
        for source in sources:
            g.add((data_node, OWL.sameAs, BASE[G.a_ns + G._get_data_node(io=source)]))
            source_class = G.recipe_graph._get_data_node(
                io=cast(IO, G.recipe_of(source))
            )
            g.add((data_node, RDF.type, BASE[G.t_ns + source_class]))
    return g


def _wf_io_to_graph(
    node_name: IO,
    data: dict,
    data_node: URIRef,
    G: SemantikonDiGraph,
    io_assignment: URIRef,
    has_specified_io: URIRef,
    t_box: bool,
) -> Graph:
    node = BASE[G.t_ns + node_name] if t_box else BASE[G.a_ns + node_name]
    g = _get_bound_graph()
    g.add((node, SNS.local_identifier, Literal(node_name.port)))
    if t_box:
        if "recipe_port" in data:
            g.add((SNS.recipe_port, RDF.type, OWL.AnnotationProperty))
            g.add((node, SNS.recipe_port, Literal(data["recipe_port"])))
        g += _to_owl_restriction(node, has_specified_io, data_node)
        g.add((node, RDFS.label, Literal(str(node_name))))
        g.add((node, RDFS.subClassOf, io_assignment))
        if "function" not in G.get_data(node_name.node):
            # Recipe order is class metadata; the PMD datatype property would
            # also make the class IRI an individual.
            g.add((SNS.parameter_position, RDF.type, OWL.AnnotationProperty))
            g.add((node, SNS.parameter_position, Literal(data["position"])))
        g.add((data_node, RDFS.subClassOf, SNS.value_specification))
        if "hash" in data:
            g += _to_owl_restriction(data_node, SNS.denoted_by, SNS.identifier)
    else:
        data_node_name = G._get_data_node(io=node_name)
        t_data_node_name = G.recipe_graph._get_data_node(
            io=cast(IO, G.recipe_of(node_name))
        )
        g.add((data_node, RDF.type, BASE[G.t_ns + t_data_node_name]))
        g.add(
            (
                data_node,
                RDFS.label,
                Literal(G.a_ns_short + data_node_name),
            )
        )
        g.add((node, RDFS.label, Literal(G.a_ns_short + str(node_name))))
        g.add((node, has_specified_io, data_node))
        if "value" in data and g.value(data_node, SNS.has_value) is None:
            g.add((data_node, SNS.has_value, Literal(data["value"])))
        if "hash" in data:
            hash_bnode = BASE[G.a_ns + data_node_name + "_hash"]
            g.add((data_node, SNS.denoted_by, hash_bnode))
            g.add((hash_bnode, RDF.type, SNS.identifier))
            g.add((hash_bnode, SNS.has_value, Literal(data["hash"])))
            g.add((hash_bnode, RDFS.label, Literal(f"{G.a_ns_short}{node_name}_hash")))
    triples = data.get("triples", [])
    if triples and not isinstance(triples[0], list | tuple):
        triples = [triples]
    else:
        triples = list(triples)
    if "derived_from" in data:
        triples.append(("self", SNS.derives_from, data["derived_from"]))
    if len(triples) > 0:
        g += _translate_triples(
            triples=triples,
            node_name=node_name,
            data_node=data_node,
            G=G,
            t_box=t_box,
        )
    if "cancels" in data:
        cancels = data["cancels"]
        if cancels and not isinstance(cancels[0], list | tuple):
            cancels = [cancels]
        for triple in cancels:
            subject, predicate, obj = (None, *triple) if len(triple) == 2 else triple
            subject = _triple_node_to_rdf(subject, node_name, data_node, G, t_box)
            if subject != data_node:
                raise ValueError("'cancels' triples must have 'self' as their subject.")
            obj = (
                obj.get_class()
                if isinstance(obj, SemantikonURI)
                else _triple_node_to_rdf(obj, node_name, data_node, G, t_box)
            )
            cancellation = BNode()
            g.add((data_node, BASE.cancels, cancellation))
            g.add((cancellation, RDF.predicate, predicate))
            g.add((cancellation, RDF.object, obj))
    return g


def _is_conditional_part(G: SemantikonDiGraph, node: Node) -> bool:
    """
    Whether the node is a part of an if/else or a while node. Whether a part
    precedes another one depends on the data, so it is not a T-Box statement.
    """
    owner = node.owner
    return (
        owner is not None
        and owner in G.nodes
        and (
            G.nodes[owner].get("type") in ("if_else", "while")
            or G.nodes[owner].get("recipe_type") in ("if", "while")
        )
    )


def _parse_precedes(
    G: SemantikonDiGraph,
    t_box: bool,
) -> Graph:
    g = _get_bound_graph()
    for node in G.nodes:
        if isinstance(node, Node):
            successors = list(_get_successor_nodes(G, node))
            if t_box:
                for succ in successors:
                    if _is_conditional_part(G, node):
                        continue
                    g += _to_owl_restriction(
                        BASE[G.t_ns + node],
                        SNS.precedes,
                        BASE[G.t_ns + succ],
                    )
            else:
                for succ in successors:
                    g.add(
                        (
                            BASE[G.a_ns + node],
                            SNS.precedes,
                            BASE[G.a_ns + succ],
                        )
                    )
    return g


def _parse_global_io(
    G: SemantikonDiGraph,
    workflow_node: URIRef,
    t_box: bool,
) -> Graph:
    g = _get_bound_graph()
    global_inputs: list[Input] = [
        n for n in G.nodes if G.in_degree(n) == 0 and isinstance(n, Input)
    ]
    global_outputs: list[Output] = [
        n for n in G.nodes if G.out_degree(n) == 0 and isinstance(n, Output)
    ]
    for io_list in (global_inputs, global_outputs):
        for io in io_list:
            if t_box:
                g += _to_owl_restriction(
                    workflow_node,
                    SNS.has_part,
                    BASE[G.t_ns + io],
                )
            else:
                g.add((workflow_node, SNS.has_part, BASE[G.a_ns + io]))
    return g


def _nx_to_kg(G: SemantikonRecipeGraph | SemantikonInstanceGraph, t_box: bool) -> Graph:
    g = _get_bound_graph()
    for node_name, data in G.nodes.data():
        data = G.get_data(node_name)
        if t_box:
            g.add((BASE[G.t_ns + node_name], RDF.type, OWL.Class))
        else:
            g.add(
                (
                    BASE[G.a_ns + node_name],
                    RDF.type,
                    BASE[G.t_ns + G.recipe_of(node_name)],
                )
            )
        if isinstance(node_name, Node):
            g += _wf_node_to_graph(
                node_name=node_name,
                data=data,
                G=G,
                t_box=t_box,
            )
        elif isinstance(node_name, (Input, AInput)):
            g += _wf_input_to_graph(
                node_name=node_name,
                data=data,
                G=G,
                t_box=t_box,
            )
        else:
            g += _wf_output_to_graph(
                node_name=node_name,
                data=data,
                G=G,
                t_box=t_box,
            )

    if t_box:
        if any(data.get("recipe_structure") for _, data in G.nodes.data()):
            g.add((SNS.recipe_connection, RDF.type, OWL.AnnotationProperty))
            for source, target in G.edges:
                if isinstance(source, IO) and isinstance(target, IO):
                    g.add(
                        (
                            BASE[G.t_ns + target],
                            SNS.recipe_connection,
                            BASE[G.t_ns + source],
                        )
                    )
        for target in G.nodes:
            sources = sorted(
                (
                    (edge["recipe_order"], BASE[G.t_ns + source])
                    for source, _, edge in G.in_edges(target, data=True)
                    if "recipe_order" in edge
                ),
                key=lambda pair: pair[0],
            )
            if sources:
                target_uri = BASE[G.t_ns + target]
                key = sha256(str((target_uri, sources)).encode("utf-8")).hexdigest()
                head: URIRef | BNode = RDF.nil
                for index in reversed(range(len(sources))):
                    item = BNode(f"recipe_sources_{key}_{index}")
                    g.add((item, RDF.first, sources[index][1]))
                    g.add((item, RDF.rest, head))
                    head = item
                g.add((SNS.recipe_sources, RDF.type, OWL.AnnotationProperty))
                g.add((target_uri, SNS.recipe_sources, head))
    g += _parse_precedes(G=G, t_box=t_box)
    return g


class _DataclassTranslator:
    """
    Internal helper class responsible for translating Python dataclasses
    into RDF TBox and ABox statements.

    This class encapsulates the recursive traversal logic and graph
    construction in order to reduce cyclomatic complexity of the public
    API functions.
    """

    def __init__(
        self,
        *,
        include_t_box: bool = True,
        include_a_box: bool = True,
    ) -> None:
        """
        Initialize the translator.

        Args:
            include_t_box: Whether to emit TBox axioms (classes, restrictions).
            include_a_box: Whether to emit ABox assertions (individuals, values).
        """
        self.include_t_box = include_t_box
        self.include_a_box = include_a_box

    def translate(
        self,
        *,
        a_node: URIRef,
        t_node: URIRef,
        value: Any,
        dtype: type,
    ) -> Graph:
        """
        Translate a single dataclass instance and its type into RDF.

        Args:
            a_node: ABox node representing the dataclass instance.
            t_node: TBox node representing the dataclass type.
            value: The Python dataclass instance.
            dtype: The dataclass type.

        Returns:
            An RDF graph containing the generated triples.
        """
        g = _get_bound_graph()

        self._translate_nested_dataclasses(
            graph=g,
            a_node=a_node,
            t_node=t_node,
            value=value,
            dtype=dtype,
        )

        field_metadata = {f.name: f.metadata for f in fields(dtype)}

        for field, annotation in dtype.__annotations__.items():
            metadata = meta_to_dict(annotation)
            metadata.update(field_metadata.get(field, {}))

            t_field = self._to_subkey(t_node, field)
            a_field = self._to_subkey(a_node, field)
            field_value = getattr(value, field, None)

            if self.include_t_box:
                self._emit_tbox(
                    graph=g,
                    parent=t_node,
                    field_node=t_field,
                    metadata=metadata,
                )

            if self.include_a_box:
                self._emit_abox(
                    graph=g,
                    parent=a_node,
                    field_node=a_field,
                    field_class=t_field,
                    metadata=metadata,
                    value=field_value,
                )

        return g

    def _to_subkey(self, node: URIRef, key: str):
        """
        Construct a deterministic sub-node for a dataclass field.

        Args:
            node: Base URIRef
            key: Field name.

        Returns:
            A new URIRef derived from the base node.
        """
        base = str(node).rsplit("_data", 1)[0]
        return node.__class__(f"{base}-{key}")

    def _translate_nested_dataclasses(
        self,
        *,
        graph: Graph,
        a_node: URIRef,
        t_node: URIRef,
        value: Any,
        dtype: type,
    ) -> None:
        """
        Recursively translate nested dataclass fields.

        Args:
            graph: Graph to populate.
            a_node: Parent ABox node.
            t_node: Parent TBox node.
            value: Dataclass instance.
            dtype: Dataclass type.
        """
        for field, field_type in dtype.__dict__.items():
            if isinstance(field_type, type) and is_dataclass(field_type):
                graph += self.translate(
                    a_node=self._to_subkey(a_node, field),
                    t_node=self._to_subkey(t_node, field),
                    value=getattr(value, field, None),
                    dtype=field_type,
                )

    @staticmethod
    def _to_field_label(field_node: URIRef) -> Literal:
        """
        Generate a human-readable label for a dataclass field.

        Args:
            field_node: URIRef representing the field.

        Returns:
            A Literal containing the field label.
        """
        return Literal(str(field_node).rsplit("#", 1)[-1].rsplit("/", 1)[-1])

    def _emit_tbox(
        self,
        *,
        graph: Graph,
        parent: URIRef,
        field_node: URIRef,
        metadata: dict,
    ) -> None:
        """
        Emit TBox axioms for a dataclass field.

        Args:
            graph: Graph to populate.
            parent: Parent class.
            field_node: Field class.
            metadata: Parsed annotation metadata.
        """
        graph += _to_owl_restriction(
            base_node=parent,
            on_property=SNS.has_part,
            target_class=field_node,
        )

        graph.add((field_node, RDFS.subClassOf, SNS.value_specification))
        graph.add((field_node, RDFS.label, self._to_field_label(field_node)))
        graph.add(
            (field_node, SNS.local_identifier, Literal(field_node.split("-")[-1]))
        )

        units = metadata.get("units", metadata.get("unit"))
        if units is not None:
            graph += _to_owl_restriction(
                base_node=field_node,
                on_property=QUDT.hasUnit,
                target_class=_units_to_uri(units),
                restriction_type=OWL.hasValue,
            )

        if "uri" in metadata:
            graph += _to_owl_restriction(
                base_node=field_node,
                on_property=SNS.specifies_value_of,
                target_class=metadata["uri"],
                restriction_type=OWL.allValuesFrom,
            )

    def _emit_abox(
        self,
        *,
        graph: Graph,
        parent: URIRef,
        field_node: URIRef,
        field_class: URIRef,
        metadata: dict,
        value: Any,
    ) -> None:
        """
        Emit ABox assertions for a dataclass field.

        Args:
            graph: Graph to populate.
            field_node: Individual representing the field value.
            field_class: Class of the field.
            metadata: Parsed annotation metadata.
            value: Python value of the field.
        """
        graph.add((parent, SNS.has_part, field_node))
        graph.add((field_node, RDF.type, field_class))
        graph.add((field_node, RDFS.label, self._to_field_label(field_node)))
        graph.add(
            (field_node, SNS.local_identifier, Literal(field_node.split("-")[-1]))
        )

        units = metadata.get("units", metadata.get("unit"))
        if units is not None:
            graph.add((field_node, QUDT.hasUnit, _units_to_uri(units)))

        if "uri" in metadata:
            instance = URIRef(str(field_node) + "_uri")
            graph.add((instance, RDF.type, metadata["uri"]))
            graph.add((field_node, SNS.specifies_value_of, instance))

        if value is not None:
            graph.add((field_node, SNS.has_value, Literal(value)))


def extract_dataclass(
    graph: Graph,
    include_t_box: bool = True,
    include_a_box: bool = True,
) -> Graph:
    """
    Extract dataclass-backed SNS.has_value entries from a graph and translate
    them into RDF TBox and/or ABox triples.

    This function preserves the original public API while delegating
    the translation logic to an internal helper class.

    Args:
        graph: Input RDF graph.
        include_t_box: Whether to include TBox axioms.
        include_a_box: Whether to include ABox assertions.

    Returns:
        A new RDF graph containing the extracted triples.
    """
    out = _get_bound_graph()
    translator = _DataclassTranslator(
        include_t_box=include_t_box,
        include_a_box=include_a_box,
    )

    for subj, obj in graph.subject_objects(SNS.has_value):
        assert isinstance(obj, Literal)
        py_value = obj.toPython()
        if not is_dataclass(py_value):
            continue

        t_node = graph.value(subj, RDF.type, any=False)

        assert isinstance(subj, URIRef)
        assert isinstance(t_node, URIRef)
        out += translator.translate(
            a_node=subj,
            t_node=t_node,
            value=py_value,
            dtype=type(py_value),
        )

    return out


def _get_successor_nodes(G, node_name):
    for out in G.successors(node_name):
        for inp in G.successors(out):
            for succ in G.successors(inp):
                if isinstance(succ, Node):
                    yield succ


def _to_owl_restriction(
    base_node: URIRef | None,
    on_property: URIRef,
    target_class: URIRef | Literal,
    restriction_type: URIRef = OWL.someValuesFrom,
) -> Graph:
    g = _get_bound_graph()
    restriction_node = BNode(
        sha256(
            str((base_node, on_property, target_class, restriction_type)).encode(
                "utf-8"
            )
        ).hexdigest()
    )

    # Build the restriction
    g.add((restriction_node, RDF.type, OWL.Restriction))
    g.add((restriction_node, OWL.onProperty, on_property))
    g.add((restriction_node, restriction_type, target_class))
    if base_node is not None:
        g.add((base_node, RDFS.subClassOf, restriction_node))

    return g


def _get_undefined_connections(g, term):
    query = "\n".join(
        [f"PREFIX {key}: <{value}>" for key, value in dict(g.namespaces()).items()]
    )
    query += f"""
    SELECT ?rnode WHERE {{
      ?class rdfs:subClassOf ?rnode .
      ?rnode a owl:Restriction .
      ?rnode owl:onProperty {term} .
      ?instance a ?class .
      FILTER NOT EXISTS {{
        ?instance {term} ?bnode .
      }}
    }}"""
    return [item for items in g.query(query) for item in items]


class _OWLToSHACLConverter:
    def __init__(self, owl_graph: Graph, excluded_nodes: list[BNode] | None = None):
        """
        Initialize the converter with an OWL graph and optional excluded nodes.
        """
        self.owl_graph = owl_graph
        self.excluded_nodes = excluded_nodes

    @staticmethod
    def _new_shacl_graph():
        shacl_graph = _get_bound_graph()
        shacl_graph.bind("sh", str(SH))
        shacl_graph.bind("sns", str(BASE))
        return shacl_graph

    def _iter_supported_restrictions(self):
        """
        Yield (base_class, property, restriction_type, value) tuples
        for supported OWL restrictions.
        """
        for r in self.owl_graph.subjects(RDF.type, OWL.Restriction):
            if self.excluded_nodes is not None and r in self.excluded_nodes:
                continue
            prop = self.owl_graph.value(r, OWL.onProperty)
            if prop is None:
                continue
            for restriction_type in (
                OWL.someValuesFrom,
                OWL.hasValue,
                OWL.allValuesFrom,
            ):
                value = self.owl_graph.value(r, restriction_type)
                if value is None:
                    continue

                for base_cls in self.owl_graph.subjects(RDFS.subClassOf, r):
                    yield base_cls, prop, restriction_type, value

    def _translate_restrictions(self) -> Graph:
        node_shapes: dict[URIRef, BNode] = {}
        shacl_graph = self._new_shacl_graph()
        for base_cls, prop, rtype, value in self._iter_supported_restrictions():

            # One NodeShape per base class
            if not (ns := node_shapes.get(base_cls)):
                ns = BNode()
                node_shapes[base_cls] = ns
                shacl_graph.add((ns, RDF.type, SH.NodeShape))
                shacl_graph.add((ns, SH.targetClass, base_cls))

            ps = BNode()
            shacl_graph.add((ps, RDF.type, SH.PropertyShape))
            shacl_graph.add((ps, SH.path, prop))

            if rtype == OWL.someValuesFrom:
                # Existential restriction:
                # ∃ prop . C  →  qualifiedValueShape + qualifiedMinCount
                qvs = BNode()
                shacl_graph.add((qvs, SH["class"], value))

                shacl_graph.add((ps, SH.qualifiedValueShape, qvs))
                shacl_graph.add((ps, SH.qualifiedMinCount, Literal(1)))

            elif rtype == OWL.hasValue:
                shacl_graph.add((ps, SH.hasValue, value))

            elif rtype == OWL.allValuesFrom:
                # Universal restriction:
                # ∀ prop . C  →  class
                shacl_graph.add((ps, SH["class"], value))

            shacl_graph.add((ns, SH.property, ps))
        return shacl_graph

    def _translate_disjoint_with(self) -> Graph:
        """
        Translate OWL disjointWith axioms into SHACL shapes with sh:not.
        """
        node_shapes: dict[URIRef, BNode] = {}
        shacl_graph = self._new_shacl_graph()
        for cls in self.owl_graph.subjects(RDF.type, OWL.Class):
            disjoints = list(self.owl_graph.objects(cls, OWL.disjointWith))
            if not disjoints:
                continue

            # Create a NodeShape for the class if it doesn't exist
            assert isinstance(cls, URIRef)
            if not (ns := node_shapes.get(cls)):
                ns = BNode()
                node_shapes[cls] = ns
                shacl_graph.add((ns, RDF.type, SH.NodeShape))
                shacl_graph.add((ns, SH.targetClass, cls))

            # Create a shape that represents the disjoint classes
            disjoint_shape = BNode()
            shacl_graph.add((disjoint_shape, RDF.type, SH.NodeShape))
            for disjoint_cls in disjoints:
                shacl_graph.add((disjoint_shape, SH.targetClass, disjoint_cls))

            # Add a sh:not constraint to the original shape
            shacl_graph.add((ns, SH["not"], disjoint_shape))
        return shacl_graph

    def convert(self) -> Graph:
        """
        Convert the OWL logics into SHACL shapes, including both restrictions
        and disjointness axioms.
        """
        shacl_graph = self._translate_restrictions()
        shacl_graph += self._translate_disjoint_with()
        return shacl_graph


def owl_restrictions_to_shacl(
    owl_graph: Graph, excluded_nodes: list[BNode] | None = None
) -> Graph:
    """
    Convert OWL restrictions in the given graph to SHACL shapes.

    This function is a wrapper around the _OWLToSHACLConverter class.
    """
    converter = _OWLToSHACLConverter(owl_graph, excluded_nodes)
    return converter.convert()
