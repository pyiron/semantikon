import os
import unittest
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import dedent
from typing import Annotated

import flowrep as fr
from pyshacl import validate
from rdflib import OWL, RDF, RDFS, SH, XSD, Graph, Literal, Namespace, compare
from rdflib.compare import graph_diff

from semantikon import kg_to_flowrep as kgf
from semantikon import ontology as onto
from semantikon.metadata import SemantikonURI, meta, u
from semantikon.visualize import visualize_recipe

EX: Namespace = Namespace("http://example.org/")
PMD: Namespace = Namespace("https://w3id.org/pmd/co/PMD_")
UNIT: Namespace = Namespace("http://qudt.org/vocab/unit/")


prefixes = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix obi: <http://purl.obolibrary.org/obo/OBI_> .
@prefix sns: <http://pyiron.org/ontology/> .
@prefix ro: <http://purl.obolibrary.org/obo/RO_> .
@prefix pmdco: <https://w3id.org/pmd/co/PMD_> .
@prefix ex: <http://example.org/> .
"""

sparql_prefixes = prefixes.replace("@prefix ", "PREFIX ").replace(" .\n", "\n")


def add_one(x):
    y = x + 1
    return y


@fr.workflow
def add_two(a):
    b = add_one(a)
    c = add_one(b)
    return c


@fr.workflow
def add_three(alpha):
    beta = add_two(alpha)
    gamma = add_two(beta)
    return gamma


def upstream_node(a) -> Annotated[object, {"uri": EX.Upstream}]:
    b = a
    return b


def downstream_node(x: Annotated[object, {"uri": EX.Downstream}]):
    y = x
    return y


@fr.workflow
def undefined_specificity(a):
    b = upstream_node(a)
    y = downstream_node(b)
    return y


def get_speed(
    distance: Annotated[
        float, {"uri": PMD["0040001"], "units": "meter", "label": "Distance"}
    ],
    time: Annotated[float, {"units": "second"}],
) -> Annotated[float, {"units": "meter/second", "uri": EX.Velocity, "label": "speed"}]:
    """some random docstring"""
    speed = distance / time
    return speed


@meta(uri=EX.get_kinetic_energy)
def get_kinetic_energy(
    mass: Annotated[float, {"uri": PMD["0020133"], "units": "kilogram"}],
    velocity: Annotated[float, {"units": "meter/second", "uri": EX.Velocity}],
) -> Annotated[
    float, {"uri": PMD["0020142"], "units": "joule", "label": "kinetic_energy"}
]:
    return 0.5 * mass * velocity**2


@fr.workflow
def my_kinetic_energy_workflow(
    distance: Annotated[float, {"uri": PMD["0040001"]}], time, mass
):
    speed = get_speed(distance, time)
    kinetic_energy = get_kinetic_energy(mass, speed)
    return kinetic_energy


def get_kinetic_energy_wrong_units(
    mass: Annotated[float, {"uri": PMD["0020133"], "units": "kilogram"}],
    velocity: Annotated[float, {"units": "angstrom", "uri": EX.Velocity}],
) -> Annotated[float, {"uri": PMD["0020142"], "units": "joule"}]:
    return 0.5 * mass * velocity**2


def get_kinetic_energy_wrong_uri(
    mass: Annotated[float, {"units": "kilogram"}],
    velocity: Annotated[float, {"units": "meter/second", "uri": EX.WrongURI}],
) -> Annotated[float, {"uri": PMD["0020142"], "units": "joule"}]:
    return 0.5 * mass * velocity**2


def get_speed_not_annotated(distance, time) -> float:
    return distance / time


@dataclass
class NewSpeedData:
    distance: Annotated[float, {"uri": PMD["0040001"], "units": "meter"}]
    time: float = field(metadata={"units": "second"})


def get_speed_with_dataclass(speed_data: NewSpeedData):
    speed = speed_data.distance / speed_data.time
    return speed


def f_triples(
    a: Annotated[float, {"uri": EX.Something}],
    b: Annotated[float, {"triples": ("self", EX.relatedTo, "inputs.a")}],
) -> Annotated[
    float,
    {
        "triples": ((EX.hasSomeRelation, "inputs.b")),
        "derived_from": "inputs.a",
        "uri": EX.SomethingElse,
    },
]:
    return a


@fr.workflow
def wf_triples(a, b):
    a = f_triples(a, b)
    return a


@fr.workflow
def wf_nested_triples(a, b):
    result = wf_triples(a, b)
    one = add_one(result)
    return one


@fr.workflow
def loop_workflow(values=(1, 2, 3), x=2):
    result = []
    for v in values:
        a = add_one(v)
        result.append(a)
    return result


class Meal:
    pass


def prepare_pizza() -> Annotated[Meal, {"uri": EX.Pizza}]:
    return Meal()


def eat(meal: Annotated[Meal, {"uri": EX.Meal}]) -> str:
    return "I am full after eating "


@fr.workflow
def eat_pizza():
    pizza = prepare_pizza()
    comment = eat(pizza)
    return comment


class Drink:
    pass


@fr.workflow
def swallow_pizza_painfully(drink: Annotated[Drink, {"uri": EX.Water}]):
    x = eat(drink)
    return x


uri_color = SemantikonURI(EX.Color)
uri_cleaned = SemantikonURI(EX.Cleaned)


class Clothes:
    pass


def add_properties(clothes: Clothes) -> u(
    Clothes,
    triples=(
        (EX.hasProperty, uri_color),
        (EX.hasProperty, uri_cleaned),
        (EX.otherProperty, EX.otherValue),
    ),
    units=UNIT.M,
):
    return clothes


def remove_properties(clothes: Clothes) -> u(
    Clothes,
    derived_from="inputs.clothes",
    cancels=((EX.hasProperty, uri_color), ("self", onto.QUDT.hasUnit, UNIT.M)),
    triples=(EX.hasProperty, uri_cleaned),
):
    return clothes


def remove_color_by_class(
    clothes: Clothes,
) -> u(Clothes, derived_from="inputs.clothes", cancels=(EX.hasProperty, EX.Color)):
    return clothes


def pass_properties(clothes: Clothes) -> u(Clothes, derived_from="inputs.clothes"):
    return clothes


def readd_properties(clothes: Clothes) -> u(
    Clothes,
    derived_from="inputs.clothes",
    cancels=(EX.hasProperty, uri_color),
    triples=((EX.hasProperty, uri_color), (EX.newProperty, EX.newValue)),
):
    return clothes


def invalid_cancellation(clothes: Clothes) -> u(
    Clothes,
    derived_from="inputs.clothes",
    cancels=("inputs.clothes", EX.hasProperty, uri_color),
):
    return clothes


def missing_derivation(
    clothes: Clothes,
) -> Annotated[Clothes, {"cancels": (EX.hasProperty, uri_color)}]:
    return clothes


@fr.workflow
def cancellation_workflow(clothes):
    original = add_properties(clothes)
    removed = remove_properties(original)
    result = pass_properties(removed)
    return result


@fr.workflow
def cancellation_by_class_workflow(clothes):
    original = add_properties(clothes)
    removed = remove_color_by_class(original)
    result = pass_properties(removed)
    return result


@fr.workflow
def readdition_workflow(clothes):
    original = add_properties(clothes)
    result = readd_properties(original)
    return result


@fr.workflow
def invalid_cancellation_workflow(clothes):
    result = invalid_cancellation(clothes)
    return result


@fr.workflow
def missing_derivation_workflow(clothes):
    result = missing_derivation(clothes)
    return result


def wash(
    clothes: Clothes,
) -> Annotated[
    Clothes,
    {"triples": (EX.hasProperty, uri_cleaned), "derived_from": "inputs.clothes"},
]:
    return clothes


def dye(
    clothes: Clothes, color="blue"
) -> Annotated[
    Clothes, {"triples": (EX.hasProperty, uri_color), "derived_from": "inputs.clothes"}
]:
    return clothes


def sell(
    clothes: Annotated[
        Clothes,
        {
            "restrictions": (
                ((OWL.onProperty, EX.hasProperty), (OWL.someValuesFrom, EX.Cleaned)),
                ((OWL.onProperty, EX.hasProperty), (OWL.someValuesFrom, EX.Color)),
            )
        },
    ],
) -> int:
    return 10


def sell_with_shacl(
    clothes: Annotated[
        Clothes,
        {
            "restrictions": (
                (
                    (SH.path, EX.hasProperty),
                    (SH.minCount, Literal(1)),
                    (SH["class"], EX.Cleaned),
                ),
            )
        },
    ],
) -> int:
    return 10


def sell_without_color(
    clothes: Annotated[
        Clothes,
        # Different shape from above
        {
            "restrictions": (
                (OWL.onProperty, EX.hasProperty),
                (OWL.someValuesFrom, EX.Cleaned),
            )
        },
    ],
) -> int:
    return 10


@dataclass
class Input:
    T: Annotated[float, {"units": "kelvin"}]
    n: int

    @dataclass
    class parameters:
        a: int = 2

    class not_dataclass:
        b: int = 3


@dataclass
class Output:
    E: Annotated[float, {"units": "electron_volt", "uri": EX.Energy}]
    L: Annotated[float, {"units": "nanometer"}]


def run_md(inp: Input, E=1.0) -> Output:
    out = Output(E=E, L=2.0)
    return out


class Unhashable:
    pass


def get_unhashable(uh: Unhashable):
    return uh


def add(a: int, b: int) -> int:
    return a + b


def mul(x: int, y: int) -> int:
    return x * y


@fr.workflow
def multiple_connection(a, b):
    c = add(a, b)
    d = mul(a, c)
    e = add(d, c)
    return e


@fr.workflow
def get_run_md(inp: Input, E=1.0):
    result = run_md(inp)
    return result


@fr.workflow
def workflow_with_default_values(distance=2, time=1, mass=4):
    speed = get_speed(distance, time)
    kinetic_energy = get_kinetic_energy(mass, speed)
    return kinetic_energy


@fr.workflow
def my_correct_workflow(clothes: Clothes) -> int:
    dyed_clothes = dye(clothes)
    washed_clothes = wash(dyed_clothes)
    money = sell(washed_clothes)
    return money


@fr.workflow
def my_wrong_workflow(clothes: Clothes) -> int:
    washed_clothes = wash(clothes)
    money = sell(washed_clothes)
    return money


@fr.workflow
def my_simple_workflow(clothes: Clothes) -> int:
    washed_clothes = wash(clothes)
    money = sell_without_color(washed_clothes)
    return money


@fr.workflow
def my_shacl_workflow(clothes: Clothes) -> int:
    washed_clothes = wash(clothes)
    money = sell_with_shacl(washed_clothes)
    return money


@fr.workflow
def my_shacl_wrong_workflow(clothes: Clothes) -> int:
    money = sell_with_shacl(clothes)
    return money


@fr.workflow
def my_kinetic_energy_workflow_wrong_units(
    distance: Annotated[float, {"uri": PMD["0040001"]}], time, mass
):
    speed = get_speed(distance, time)
    kinetic_energy = get_kinetic_energy_wrong_units(mass, speed)
    return kinetic_energy


@fr.workflow
def my_kinetic_energy_workflow_wrong_uri(
    distance: Annotated[float, {"uri": PMD["0040001"]}], time, mass
):
    speed = get_speed(distance, time)
    kinetic_energy = get_kinetic_energy_wrong_uri(mass, speed)
    return kinetic_energy


@fr.workflow
def my_kinetic_energy_workflow_not_annotated(
    distance: Annotated[float, {"uri": PMD["0040001"]}], time, mass
):
    speed = get_speed_not_annotated(distance, time)
    kinetic_energy = get_kinetic_energy(mass, speed)
    return kinetic_energy


@fr.workflow
def workflow_with_dataclass(speed_data, mass):
    speed = get_speed_with_dataclass(speed_data)
    kinetic_energy = get_kinetic_energy(mass, speed)
    return kinetic_energy


@fr.workflow
def my_unhashable_inputs(uh):
    result = get_unhashable(uh)
    return result


def use_derived_from_wrongly_in_input(
    x: Annotated[float, {"derived_from": "inputs.x"}],
):
    return x


@fr.workflow
def workflow_with_wrong_derived_from(x):
    result = use_derived_from_wrongly_in_input(x)
    return result


@fr.workflow
def workflow_with_derived_from_and_no_uri(
    x: Annotated[float, {"uri": EX.Something}],
) -> Annotated[float, {"derived_from": "inputs.x"}]:
    result = add_one(x)
    return result


@fr.workflow
def workflow_with_derived_from_and_with_uri(
    x: Annotated[float, {"uri": EX.Something}],
) -> Annotated[float, {"derived_from": "inputs.x", "uri": EX.SomethingElse}]:
    result = add_one(x)
    return result


@fr.workflow
def workflow_with_derived_from_and_with_no_uri_at_all(
    x: float,
) -> Annotated[float, {"derived_from": "inputs.x"}]:
    result = add_one(x)
    return result


@fr.workflow
def workflow_with_wrong_derived_from_in_output(
    x,
) -> Annotated[float, {"derived_from": "inputs.y"}]:
    result = add_one(x)
    return result


@fr.workflow
def passthrough_input_workflow(x):
    return x


@fr.workflow
def workflow_with_constant(x):
    doubled = fr.std.mul(2, x)
    return doubled


@fr.workflow
def workflow_with_two_identical_constants(x):
    doubled = fr.std.mul(2, x)
    shifted = fr.std.add(2, doubled)
    return shifted


def tag(text: str, body: str) -> str:
    return text + body


@fr.workflow
def workflow_with_markup_constant(body):
    tagged = tag("<b> & </b>", body)
    return tagged


class TestOntology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maxDiff = None
        cls.static_dir = Path(__file__).parent.parent / "static"

    def test_uri_specificity(self):
        for source_more_specific in [True, False]:
            with self.subTest(f"source_more_specific={source_more_specific}"):
                g = onto.get_knowledge_graph(undefined_specificity.flowrep_recipe)

                if source_more_specific:
                    g.add((EX.Upstream, RDFS.subClassOf, EX.Downstream))
                else:
                    g.add((EX.Downstream, RDFS.subClassOf, EX.Upstream))
                v = onto.validate_values(g)
                self.assertEqual(
                    v[0],
                    source_more_specific,
                    msg="Dataflow type validation requires that upstream sources be "
                    "as-or-more-specific than downstream targets. This requirement "
                    "also holds for 'meaning' types carried by the `uri=` annotation. "
                    "Here, upstream and downstream URIs are not the same, and thus we "
                    "require specificity directionality to hold.",
                )

    def test_get_knowledge_graph_type_coercion(self):
        flowrep_recipe = my_kinetic_energy_workflow.flowrep_recipe
        flowrep_data = fr.tools.recipe2data(flowrep_recipe)

        graphs = [
            onto.get_knowledge_graph(target)
            for target in (flowrep_recipe, flowrep_data)
        ]
        self.assertTrue(compare.isomorphic(graphs[0], graphs[1]))

        with self.assertRaises(TypeError, msg="Uncoercible data should raise cleanly"):
            onto.get_knowledge_graph(42)

    def test_my_kinetic_energy_workflow_graph(self):
        g = onto.get_knowledge_graph(my_kinetic_energy_workflow.flowrep_recipe)

        query = f"""
        PREFIX qudt: <http://qudt.org/schema/qudt/>
        PREFIX unit: <http://qudt.org/vocab/unit/>
        PREFIX sns: <{onto.BASE}>
        PREFIX obi: <http://purl.obolibrary.org/obo/OBI_>

        ASK {{
            ?output a sns:Wafc60850_my_kinetic_energy_workflow-outputs-kinetic_energy .
            ?output ro:0000057 ?data .
            ?data qudt:hasUnit unit:J .
        }}"""
        self.assertTrue(
            g.query(query).askAnswer,
            msg=g.serialize() + """
            The reason why this test failed is probably because the representation
            of the workflow graph changed and therefore also its hash value
            (starting with W in the URI)
            """,
        )

        recipe = my_kinetic_energy_workflow.flowrep_recipe
        for target in (g, fr.tools.recipe2data(recipe), recipe):
            with self.subTest(f"Type coercion {target}"):
                self.assertTrue(onto.validate_values(target)[0])

    def test_to_restrictions(self):
        # Common reference graph for single target class
        single_target_text = prefixes + dedent("""\
        <http://example.org/origin> rdfs:subClassOf [ a owl:Restriction ;
                    owl:onProperty <http://example.org/some_predicate> ;
                    owl:someValuesFrom <http://example.org/destination> ],
                <http://example.org/my_class> .
        """)
        g_ref_single = Graph()
        g_ref_single.parse(data=single_target_text, format="turtle")

        with self.subTest("Single target class as list"):
            g = onto._to_owl_restriction(
                EX["origin"], EX["some_predicate"], EX["destination"]
            )
            g.add((EX["origin"], RDFS.subClassOf, EX["my_class"]))
            _, in_first, in_second = graph_diff(g, g_ref_single)
            self.assertEqual(
                len(in_second), 0, msg=f"Missing triples: {in_second.serialize()}"
            )
            self.assertEqual(
                len(in_first), 0, msg=f"Unexpected triples: {in_first.serialize()}"
            )

        with self.subTest("Multiple target classes"):
            text = prefixes + dedent("""\
            <http://example.org/origin> rdfs:subClassOf [ a owl:Restriction ;
                        owl:onProperty <http://example.org/some_predicate> ;
                        owl:someValuesFrom <http://example.org/dest1> ],
                    [ a owl:Restriction ;
                        owl:onProperty <http://example.org/some_predicate> ;
                        owl:someValuesFrom <http://example.org/dest2> ],
                    <http://example.org/my_class> .
            """)
            g_ref = Graph()
            g_ref.parse(data=text, format="turtle")
            g = Graph()
            for cl in [EX["dest1"], EX["dest2"]]:
                g += onto._to_owl_restriction(EX["origin"], EX["some_predicate"], cl)
            g.add((EX["origin"], RDFS.subClassOf, EX["my_class"]))
            _, in_first, in_second = graph_diff(g, g_ref)
            self.assertEqual(
                len(in_second), 0, msg=f"Missing triples: {in_second.serialize()}"
            )
            self.assertEqual(
                len(in_first), 0, msg=f"Unexpected triples: {in_first.serialize()}"
            )

        with self.subTest("owl:hasValue instead of owl:someValuesFrom"):
            text = prefixes + dedent("""\
            <http://example.org/origin> rdfs:subClassOf [ a owl:Restriction ;
                        owl:hasValue <http://example.org/destination> ;
                        owl:onProperty <http://example.org/some_predicate> ],
                    <http://example.org/my_class> .
            """)
            g_ref = Graph()
            g_ref.parse(data=text, format="turtle")
            g = onto._to_owl_restriction(
                EX["origin"],
                EX["some_predicate"],
                EX["destination"],
                restriction_type=OWL.hasValue,
            )
            g.add((EX["origin"], RDFS.subClassOf, EX["my_class"]))
            _, in_first, in_second = graph_diff(g, g_ref)
            self.assertEqual(
                len(in_second), 0, msg=f"Missing triples: {in_second.serialize()}"
            )
            self.assertEqual(
                len(in_first), 0, msg=f"Unexpected triples: {in_first.serialize()}"
            )

    def test_shacl_validation(self):
        g = onto.get_knowledge_graph(my_kinetic_energy_workflow.flowrep_recipe)
        shacl = onto.owl_restrictions_to_shacl(g)
        self.assertTrue(validate(g, shacl_graph=shacl)[0])

    def test_derives_from(self):
        wf_recipe = wf_triples.flowrep_recipe
        g = onto.get_knowledge_graph(wf_recipe, include_a_box=False, prefix="T")
        query = sparql_prefixes + dedent("""\
        SELECT ?main_class WHERE {
            ?derivedFrom owl:someValuesFrom ?input_class .
            ?derivedFrom owl:onProperty ro:0001000 .
            ?main_class rdfs:subClassOf ?derivedFrom .
            ?input_class rdfs:subClassOf obi:0001933 .
        }
        """)
        self.assertEqual(len(g.query(query)), 1)
        self.assertEqual(
            next(iter(g.query(query)))["main_class"],
            onto.BASE["T_wf_triples-f_triples_0-outputs-a_data"],
        )
        g = onto.get_knowledge_graph(wf_recipe, include_t_box=False, prefix="T")
        query = sparql_prefixes + dedent("""
        ASK WHERE {
            ?output a sns:T_wf_triples-f_triples_0-outputs-a_data .
            ?input a sns:T_wf_triples-inputs-a_data .
            ?output ro:0001000 ?input .
        }
        """)
        self.assertTrue(g.query(query).askAnswer)

    def test_triples(self):
        wf_recipe = wf_triples.flowrep_recipe
        g = onto.get_knowledge_graph(wf_recipe, include_t_box=False, prefix="T")

        with self.subTest("workflow instance exists"):
            workflows = list(g.subjects(RDF.type, onto.BASE.T_wf_triples))
            self.assertEqual(len(workflows), 1)

        wf = workflows[0]

        with self.subTest("workflow has a function activity part"):
            parts = list(g.objects(wf, onto.BFO["0000051"]))
            fn_activities = [
                p
                for p in parts
                if (
                    p,
                    onto.RO["0000059"],
                    onto.BASE[f"{__name__}-f_triples-not_defined".replace(".", "-")],
                )
                in g
            ]
            self.assertEqual(len(fn_activities), 1)

        with self.subTest("cross-input data relations preserved"):
            query = sparql_prefixes + dedent("""
            ASK {
                ?b_data a sns:T_wf_triples-inputs-b_data .
                ?a_data a sns:T_wf_triples-inputs-a_data .
                ?b_data ex:relatedTo ?a_data .
            }
            """)
            self.assertTrue(g.query(query).askAnswer)
            query = sparql_prefixes + dedent("""
            ASK {
                ?output a sns:T_wf_triples-f_triples_0-outputs-a_data .
                ?input a sns:T_wf_triples-inputs-b_data .
                ?output ex:hasSomeRelation ?input .
            }
            """)
            self.assertTrue(g.query(query).askAnswer)
        g = onto.get_knowledge_graph(wf_recipe)
        self.assertTrue(onto.validate_values(g)[0])

    def test_type_checking(self):
        graph = onto.get_knowledge_graph(eat_pizza.flowrep_recipe)
        self.assertFalse(onto.validate_values(graph)[0], msg=graph.serialize())
        graph = onto.get_knowledge_graph(my_kinetic_energy_workflow.flowrep_recipe)
        verdict, _, report = onto.validate_values(graph)
        self.assertTrue(verdict, msg=report)

        graph = onto.get_knowledge_graph(
            my_kinetic_energy_workflow_wrong_units.flowrep_recipe
        )
        self.assertFalse(onto.validate_values(graph)[0])

        graph = onto.get_knowledge_graph(
            my_kinetic_energy_workflow_wrong_uri.flowrep_recipe
        )
        self.assertFalse(onto.validate_values(graph)[0])

        graph = onto.get_knowledge_graph(
            my_kinetic_energy_workflow_not_annotated.flowrep_recipe
        )
        self.assertFalse(onto.validate_values(graph, strict_typing=True)[0])
        self.assertTrue(onto.validate_values(graph, strict_typing=False)[0])

    def test_restrictions(self):
        graph = onto.get_knowledge_graph(my_correct_workflow.flowrep_recipe)
        self.assertTrue(onto.validate_values(graph)[0])

        graph = onto.get_knowledge_graph(my_wrong_workflow.flowrep_recipe)
        self.assertFalse(onto.validate_values(graph)[0])

        graph = onto.get_knowledge_graph(my_simple_workflow.flowrep_recipe)
        self.assertTrue(onto.validate_values(graph)[0])

        graph = onto.get_knowledge_graph(my_shacl_workflow.flowrep_recipe)
        verdict, _, report = onto.validate_values(graph)
        self.assertTrue(verdict, msg=report)

        graph = onto.get_knowledge_graph(my_shacl_wrong_workflow.flowrep_recipe)
        self.assertFalse(onto.validate_values(graph)[0])

    def test_visualize(self):
        g = onto.get_knowledge_graph(my_kinetic_energy_workflow.flowrep_recipe)
        from graphviz.graphs import Digraph

        self.assertIsInstance(visualize_recipe(g), Digraph)

    def test_visualize_with_constant(self):
        g = onto.get_knowledge_graph(workflow_with_constant.flowrep_recipe)
        dot = visualize_recipe(g)

        self.assertNotIn(
            "workflow_with_constant-constant_0",
            dot.source,
            msg="The constant node itself should not be drawn",
        )
        self.assertIn(
            "<U>2</U>",
            dot.source,
            msg="The constant's value should be drawn in its own box, the way a "
            "function node draws the function it concretizes",
        )
        self.assertIn(
            "pmdco:has_value",
            dot.source,
            msg="The edge to the value box should be labelled like the other "
            "renamed predicates, not by its bare PMD number",
        )

    def test_visualize_draws_one_value_box_per_constant_node(self):
        g = onto.get_knowledge_graph(
            workflow_with_two_identical_constants.flowrep_recipe
        )
        dot = visualize_recipe(g)

        self.assertEqual(
            dot.source.count("<U>2</U>"),
            2,
            msg="Two constant nodes that happen to hold the same value are one "
            "RDF literal but two workflow nodes, so they need two boxes",
        )

    def test_visualize_escapes_constant_values(self):
        g = onto.get_knowledge_graph(workflow_with_markup_constant.flowrep_recipe)
        dot = visualize_recipe(g)

        self.assertIn(
            "&lt;b&gt; &amp; &lt;/b&gt;",
            dot.source,
            msg="Constant values are drawn inside an HTML-like label, so markup "
            "in them must be escaped or the label is malformed",
        )

    def test_docstring(self):
        g = onto.get_knowledge_graph(my_kinetic_energy_workflow.flowrep_recipe)
        bnode = list(g.subjects(RDF.type, onto.SNS.textual_entity))
        self.assertEqual(len(bnode), 1)
        self.assertEqual(
            g.value(bnode[0], onto.SNS.has_value), Literal("some random docstring")
        )

    def test_function_metadata(self):
        graph = onto.get_knowledge_graph(my_kinetic_energy_workflow.flowrep_recipe)
        # Check that the main subject exists
        main_subject = onto.BASE[
            f"{__name__}-get_kinetic_energy-not_defined".replace(".", "-")
        ]
        self.assertIn((main_subject, RDF.type, onto.PMD["0000010"]), graph)

        # Check input specifications
        input_specifications = list(graph.objects(main_subject, onto.SNS.has_part))
        self.assertEqual(len(input_specifications), 3)  # 2 inputs and 1 output

        # Check the first input specification (mass)
        query = sparql_prefixes + """
            SELECT ?input WHERE {
              ?input a ?bnode .
              ?bnode a owl:Restriction .
              ?bnode owl:onProperty iao:0000136 .
              ?bnode owl:allValuesFrom pmdco:0020133 .
            }"""
        mass_spec = list(graph.query(query))
        self.assertEqual(len(mass_spec), 1)
        self.assertIn((mass_spec[0][0], RDF.type, onto.SNS.input_specification), graph)
        self.assertIn(
            (mass_spec[0][0], onto.SNS.local_identifier, Literal("mass")), graph
        )
        self.assertIn(
            (mass_spec[0][0], onto.SNS.has_parameter_position, Literal(0)), graph
        )

        # Check the output specification
        query = sparql_prefixes + """
            SELECT ?output WHERE {
              ?output a ?bnode .
              ?bnode a owl:Restriction .
              ?bnode owl:onProperty iao:0000136 .
              ?bnode owl:allValuesFrom pmdco:0020142 .
            }"""
        output_spec = list(graph.query(query))
        self.assertEqual(len(output_spec), 1)
        self.assertIn(
            (output_spec[0][0], RDF.type, onto.SNS.output_specification), graph
        )
        self.assertIn(
            (output_spec[0][0], onto.SNS.local_identifier, Literal("kinetic_energy")),
            graph,
        )
        self.assertIn(
            (output_spec[0][0], onto.SNS.has_parameter_position, Literal(0)), graph
        )

    def test_run(self):
        wf_data = fr.tools.run_recipe(
            my_kinetic_energy_workflow.flowrep_recipe, distance=2, time=1, mass=4
        )
        g_run = onto.get_knowledge_graph(wf_data)
        query = sparql_prefixes + """
        SELECT ?node ?value WHERE {
          ?bnode a ?node ;
            pmdco:0000006 ?value .
        }
        """
        results = list(g_run.query(query))
        for tag, value in zip(
            [
                "my_kinetic_energy_workflow-inputs-mass_data",
                "my_kinetic_energy_workflow-get_kinetic_energy_0-outputs-kinetic_energy_data",
                "my_kinetic_energy_workflow-inputs-time_data",
                "my_kinetic_energy_workflow-get_speed_0-outputs-speed_data",
                "my_kinetic_energy_workflow-inputs-distance_data",
            ],
            [4, 8.0, 1, 2.0, 2],
        ):
            with self.subTest(f"Checking value for {tag}"):
                matched = [
                    (str(row["node"]), row["value"])
                    for row in results
                    if str(row["node"]).endswith(tag)
                ]
                self.assertEqual(len(matched), 1)
                self.assertEqual(matched[0][1].toPython(), value)
        g_run_without_data = onto.get_knowledge_graph(wf_data, remove_data=True)
        results = [d[0] for d in g_run_without_data.query(query)]
        for tag in [
            "my_kinetic_energy_workflow-get_kinetic_energy_0-outputs-output_data",
            "my_kinetic_energy_workflow-get_speed_0-outputs-speed_data",
        ]:
            with self.subTest(f"Checking value for {tag}"):
                self.assertFalse(any(str(r).endswith(tag) for r in results))

    def test_query_with_uri(self):
        wf_data = fr.tools.run_recipe(
            my_kinetic_energy_workflow.flowrep_recipe, distance=1.0, time=2.0, mass=3.0
        )
        graph = onto.get_knowledge_graph(wf_data)

        query = sparql_prefixes + """
        SELECT ?distance_value ?e_value WHERE {
          ?distance_datanode pmdco:0000006 ?distance_value .
          ?distance_datanode obi:0001927 ?distance_bnode .
          ?distance_bnode a pmdco:0040001 .
          ?input_node ro:0000057 ?distance_datanode .
          ?workflow_node bfo:0000051 ?input_node .
          ?workflow_node bfo:0000051 ?output_node .
          ?output_node ro:0000057 ?e_datanode .
          ?e_bnode a pmdco:0020142 .
          ?e_datanode obi:0001927 ?e_bnode .
          ?e_datanode pmdco:0000006 ?e_value .
        }
        """
        data = [d.toPython() for d in next(iter(graph.query(query)))]
        self.assertListEqual(data, [1.0, 0.375])

    def test_extract_dataclass(self):
        inp = Input(T=300.0, n=100)
        wf_data = fr.tools.run_recipe(get_run_md.flowrep_recipe, inp=inp, E=1.0)
        g = onto.get_knowledge_graph(wf_data)
        g_dc = onto.extract_dataclass(g)
        with self.subTest("temperature data"):
            for s in g_dc.subjects(RDF.type, onto.BASE["get_run_md-inputs-inp_T_data"]):
                self.assertIn((s, onto.QUDT.hasUnit, UNIT["K"]), g_dc)
                self.assertIn((s, onto.SNS.has_value, Literal(300.0)), g_dc)

        with self.subTest("particle count data"):
            # Check that the particle count data has the correct value
            for s in g_dc.subjects(RDF.type, onto.BASE["get_run_md-inputs-inp_n_data"]):
                self.assertIn((s, onto.SNS.has_value, Literal(100)), g_dc)

        with self.subTest("energy output data"):
            for s in g_dc.subjects(
                RDF.type, onto.BASE["get_run_md-run_md_0-outputs-out_E_data"]
            ):
                self.assertIn((s, onto.QUDT.hasUnit, UNIT["EV"]), g_dc)
                self.assertIn((s, onto.SNS.has_value, Literal(1.0)), g_dc)
                self.assertIn((s, onto.OBI["0001927"], None), g_dc)

        with self.subTest("length output data"):
            for s in g_dc.subjects(
                RDF.type, onto.BASE["get_run_md-run_md_0-outputs-out_L_data"]
            ):
                self.assertIn((s, onto.QUDT.hasUnit, UNIT["NanoM"]), g_dc)
                self.assertIn((s, onto.SNS.has_value, Literal(2.0)), g_dc)

        speed_data = NewSpeedData(distance=1.0, time=2.0)
        query = sparql_prefixes + """
            SELECT ?distance_value ?e_value WHERE {
              ?distance_datanode pmdco:0000006 ?distance_value .
              ?distance_datanode obi:0001927 ?distance_bnode .
              ?distance_bnode a pmdco:0040001 .
              ?distance_datanode a ?distance_class .
              ?speed_data_class rdfs:subClassOf ?has_part_bnode .
              ?has_part_bnode owl:someValuesFrom ?distance_class .
              ?has_part_bnode owl:onProperty bfo:0000051 .
              ?has_part_bnode a owl:Restriction .
              ?speed_data_datanode a ?speed_data_class .
              ?input_node ro:0000057 ?speed_data_datanode .
              ?workflow_node bfo:0000051 ?input_node .
              ?workflow_node bfo:0000051 ?output_node .
              ?output_node ro:0000057 ?e_datanode .
              ?e_bnode a pmdco:0020142 .
              ?e_datanode obi:0001927 ?e_bnode .
              ?e_datanode pmdco:0000006 ?e_value .
            }"""

        wf_data = fr.tools.run_recipe(
            workflow_with_dataclass.flowrep_recipe, speed_data=speed_data, mass=3
        )
        g = onto.get_knowledge_graph(wf_data, extract_dataclasses=False)
        self.assertListEqual(list(g.query(query)), [])
        sec = onto._units_to_uri("second")
        self.assertEqual(len(list(g.subjects(onto.QUDT.hasUnit, sec))), 0)
        g = onto.get_knowledge_graph(wf_data, extract_dataclasses=True)
        self.assertGreater(len(list(g.subjects(onto.QUDT.hasUnit, sec))), 0)
        self.assertListEqual(
            [d.toPython() for d in next(iter(g.query(query)))], [1, 0.375]
        )

    def test_function_to_knowledge_graph(self):
        g = onto.function_to_knowledge_graph(get_speed)
        g += onto.function_to_knowledge_graph(get_kinetic_energy)
        query = sparql_prefixes + """
            SELECT ?label ?import_path WHERE {
              ?function iao:0000136 ?bnode .
              ?function iao:0000235 ?f_name .
              ?f_name pmdco:0000006 ?label .
              ?f_name a pmdco:0000100 .
              ?bnode a ex:get_kinetic_energy .
              ?function iao:0000235 ?f_module .
              ?f_module a pmdco:0000101 .
              ?f_module pmdco:0000006 ?import_path .
            }"""
        self.assertEqual(
            "get_kinetic_energy", next(row[0].toPython() for row in g.query(query))
        )
        self.assertEqual(__name__, next(row[1].toPython() for row in g.query(query)))
        query = sparql_prefixes + """
            SELECT ?label WHERE {
              ?function bfo:0000051 ?bnode .
              ?bnode pmdco:0000128 ?label .
            }"""
        g = onto.function_to_knowledge_graph(prepare_pizza)
        self.assertEqual(next(iter(g.query(query)))[0].toPython(), "output_0")

    def test_graph_to_function(self):
        graph = onto.function_to_knowledge_graph(get_kinetic_energy)
        f_node = next(graph.subjects(RDF.type, onto.SNS.workflow_function))
        parsed = kgf._graph_to_function(graph, f_node)

        self.assertEqual(parsed["data"]["qualname"], "get_kinetic_energy")
        self.assertEqual(parsed["data"]["module"], __name__)
        self.assertEqual(parsed["uri"], EX.get_kinetic_energy)
        self.assertListEqual(
            [item["arg"] for item in parsed["input_args"]], ["mass", "velocity"]
        )
        self.assertListEqual(
            [item["arg"] for item in parsed["output_args"]], ["kinetic_energy"]
        )
        self.assertTrue(
            compare.isomorphic(graph, onto._function_to_graph(**parsed)),
        )

    def test_graph_to_function_with_restrictions(self):
        graph = onto.function_to_knowledge_graph(sell)
        f_node = next(graph.subjects(RDF.type, onto.SNS.workflow_function))
        parsed = kgf._graph_to_function(graph, f_node)

        self.assertEqual(parsed["data"]["qualname"], "sell")
        self.assertIn("restrictions", parsed["input_args"][0])
        self.assertEqual(len(parsed["input_args"][0]["restrictions"]), 2)
        self.assertTrue(
            compare.isomorphic(graph, onto._function_to_graph(**parsed)),
        )

    def test_graph_to_function_requires_present_f_node(self):
        graph = onto.function_to_knowledge_graph(get_speed)
        with self.assertRaisesRegex(ValueError, "is not present in the graph"):
            _ = kgf._graph_to_function(graph, EX.missing_function)

    def test_constant_literals_survive_serialization(self):
        for value in (2, 1.5, "two", True, False, None, [10, 20, 30], {"a": [1, None]}):
            with self.subTest(value=value):
                literal = onto._constant_to_literal(value)
                graph = Graph()
                graph.add((EX.subject, EX.predicate, literal))
                reparsed = Graph().parse(
                    data=graph.serialize(format="turtle"), format="turtle"
                )
                (reloaded,) = reparsed.objects()
                self.assertEqual(
                    onto._literal_to_constant(reloaded),
                    value,
                    msg=f"{value!r} should round trip through serialized RDF",
                )

    def test_constant_scalars_keep_their_xsd_types(self):
        for value, datatype in (
            (2, XSD.integer),
            (1.5, XSD.double),
            (True, XSD.boolean),
        ):
            with self.subTest(value=value):
                self.assertEqual(
                    onto._constant_to_literal(value).datatype,
                    datatype,
                    msg="Scalar constants should stay queryable as typed literals "
                    "rather than being flattened into JSON strings",
                )

    def test_unhashable(self):
        uh = Unhashable()
        wf_data = fr.tools.run_recipe(my_unhashable_inputs.flowrep_recipe, uh=uh)
        with self.assertRaises(RuntimeError) as context:
            _ = onto.get_knowledge_graph(wf_data)
            self.assertEqual(
                str(context.exception),
                "Failed to hash workflow data - use only hashable inputs or set hash_data=False",
            )

    def test_multiple_connections(self):

        # Check that the multiple connections for c do not cause error
        _ = onto.get_knowledge_graph(multiple_connection.flowrep_recipe)

    def test_load_data(self):
        wf_data = fr.tools.run_recipe(
            my_kinetic_energy_workflow.flowrep_recipe, distance=1.0, time=2.0, mass=3.0
        )
        graph = onto.get_knowledge_graph(wf_data, store_data=True, file_name="test")
        data = onto.load_data("test.h5")
        self.assertEqual(sorted(data.values()), [0.375, 0.5])
        for key, value in data.items():
            self.assertEqual(onto.load_data("test.h5", object_location=key), value)

        file_uri = Path("test.h5").absolute().as_uri()

        # Check that exactly one file data item node exists with the correct type and URL
        file_data_items = list(graph.subjects(RDF.type, onto.NFDI["0000027"]))
        self.assertEqual(
            len(file_data_items), 1, msg="Expected exactly one file data item node"
        )
        file_data_item = file_data_items[0]
        self.assertIn(
            (file_data_item, onto.NFDI["0001008"], Literal(file_uri)),
            graph,
            msg="File data item should have has_url pointing to the file URI",
        )

        # Check that the file data item has an HDF5 format spec as a part
        hdf5_format_nodes = list(graph.subjects(RDF.type, onto.EDAM["format_3590"]))
        self.assertEqual(
            len(hdf5_format_nodes), 1, msg="Expected exactly one HDF5 format spec node"
        )
        self.assertIn(
            (file_data_item, onto.BFO["0000051"], hdf5_format_nodes[0]),
            graph,
            msg="File data item should have HDF5 format spec as a part",
        )

        # Check that each data node with a value has a corresponding file part
        q = """SELECT DISTINCT ?data_node WHERE {
            ?data_node pmdco:0000006 ?value .
            ?data_node iao:0000235 ?hash_node .
            ?hash_node a iao:0020000 .
        }"""
        data_nodes = [row[0] for row in graph.query(q)]
        self.assertEqual(len(data_nodes), 2, msg="Expected two data nodes")
        for data_node in data_nodes:
            file_parts = [
                p
                for p in graph.objects(file_data_item, onto.BFO["0000051"])
                if (p, onto.IAO["0000136"], data_node) in graph
            ]
            self.assertEqual(
                len(file_parts),
                1,
                msg=f"Expected exactly one file part for data node {data_node}",
            )

        os.remove("test.h5")

    def test_nested_workflow(self):
        query = sparql_prefixes + """
        ASK {
            sns:T_wf_nested_triples rdfs:subClassOf ?bnode .
            ?bnode a owl:Restriction .
            ?bnode owl:onProperty bfo:0000051 .
            ?bnode owl:someValuesFrom sns:T_wf_nested_triples-wf_triples_0 .
        }"""
        g = onto.get_knowledge_graph(wf_nested_triples.flowrep_recipe, prefix="T")
        self.assertTrue(g.query(query).askAnswer, msg=g.serialize())

    def test_inconsistent_workflow_and_child_node_inputs(self):
        g = onto.get_knowledge_graph(swallow_pizza_painfully.flowrep_recipe)
        self.assertTrue(
            onto.validate_values(g)[0],
            msg=dedent("""
                As long as the knowledge graph does not know that EX.Meal and
                EX.Water are disjoint, it should not raise an error
            """),
        )
        g.add((EX.Meal, OWL.disjointWith, EX.Water))
        g.add((EX.Meal, RDF.type, OWL.Class))
        g.add((EX.Water, RDF.type, OWL.Class))
        self.assertFalse(
            onto.validate_values(g)[0],
            msg=dedent("""
                Once we add that EX.Meal and EX.Water are disjoint, the workflow
                should be inconsistent because it requires an individual to be
                both a Meal and a Water.
            """),
        )

    def test_inheritance_of_derives_from(self):
        g = onto.get_knowledge_graph(wf_triples.flowrep_recipe)
        onto._inherit_properties(g)
        uri_node = next(iter(g.subjects(RDF.type, EX.Something)))
        data_node = list(g.subjects(onto.SNS.specifies_value_of, uri_node))
        self.assertIn(
            "wf_triples_0-inputs-a_0_data",
            str(data_node[0]),
            msg=dedent(f"""
                Expected only the input data node specifying value of {uri_node}
                (which should end with 'wf_triples_0-inputs-a_0_data'), found
                {data_node}
                """),
        )

    def test_cancels_inherited_properties(self):
        graph = onto.get_knowledge_graph(cancellation_workflow.flowrep_recipe)
        cancelled = next(
            node
            for node in graph.subjects(onto.BASE.cancels, None)
            if graph.value(node, onto.SNS.derives_from) is not None
        )
        source = graph.value(cancelled, onto.SNS.derives_from)
        downstream = next(graph.subjects(onto.SNS.derives_from, cancelled))
        graph = Graph().parse(data=graph.serialize(format="turtle"), format="turtle")
        onto.validate_values(graph, copy_graph=False)
        color = next(graph.subjects(RDF.type, EX.Color))
        cleaned = next(graph.subjects(RDF.type, EX.Cleaned))
        self.assertIn((source, EX.hasProperty, color), graph)
        self.assertIn((source, onto.QUDT.hasUnit, UNIT.M), graph)
        for node in (cancelled, downstream):
            self.assertNotIn((node, EX.hasProperty, color), graph)
            self.assertNotIn((node, onto.QUDT.hasUnit, UNIT.M), graph)
            self.assertIn((node, EX.hasProperty, cleaned), graph)
            self.assertIn((node, EX.otherProperty, EX.otherValue), graph)
        self.assertNotIn((downstream, onto.BASE.cancels, None), graph)

    def test_cancels_class_uri_matches_instances(self):
        for workflow in (cancellation_workflow, cancellation_by_class_workflow):
            with self.subTest(workflow=workflow):
                graph = onto.get_knowledge_graph(workflow.flowrep_recipe)
                output = next(
                    node
                    for node in graph.subjects(onto.BASE.cancels, None)
                    if graph.value(node, onto.SNS.derives_from) is not None
                )
                source = graph.value(output, onto.SNS.derives_from)
                downstream = next(graph.subjects(onto.SNS.derives_from, output))
                second_color = SemantikonURI(EX.Color)
                graph.add((source, EX.hasProperty, second_color.get_instance()))
                graph.add((second_color.get_instance(), RDF.type, EX.Color))
                graph.add((source, EX.otherProperty, second_color.get_instance()))
                graph.add((source, EX.hasProperty, EX.Color))
                graph = Graph().parse(
                    data=graph.serialize(format="turtle"), format="turtle"
                )
                onto.validate_values(graph, copy_graph=False)
                colors = set(graph.subjects(RDF.type, EX.Color))
                self.assertEqual(len(colors), 2)
                for node in (output, downstream):
                    for color in colors:
                        self.assertNotIn((node, EX.hasProperty, color), graph)
                    self.assertNotIn((node, EX.hasProperty, EX.Color), graph)
                    self.assertTrue(
                        any(
                            (node, EX.otherProperty, color) in graph for color in colors
                        )
                    )
                    self.assertIn((node, EX.otherProperty, EX.otherValue), graph)

    def test_cancels_class_without_reasoner(self):
        graph = onto.get_knowledge_graph(cancellation_by_class_workflow.flowrep_recipe)
        output = next(
            node
            for node in graph.subjects(onto.BASE.cancels, None)
            if graph.value(node, onto.SNS.derives_from) is not None
        )
        source = graph.value(output, onto.SNS.derives_from)
        graph.add((source, EX.hasProperty, EX.namedColor))
        graph.add((EX.namedColor, RDF.type, EX.Color))
        onto._inherit_properties(graph)
        self.assertNotIn((output, EX.hasProperty, EX.namedColor), graph)
        self.assertNotIn((output, EX.hasProperty, uri_color.get_instance()), graph)
        self.assertIn((output, EX.hasProperty, uri_cleaned.get_instance()), graph)

    def test_cancels_does_not_remove_explicit_triples(self):
        graph = onto.get_knowledge_graph(readdition_workflow.flowrep_recipe)
        output = next(
            node
            for node in graph.subjects(onto.BASE.cancels, None)
            if graph.value(node, onto.SNS.derives_from) is not None
        )
        onto.validate_values(graph, copy_graph=False)
        self.assertIn((output, EX.hasProperty, uri_color.get_instance()), graph)
        self.assertIn((output, EX.newProperty, EX.newValue), graph)

    def test_cancels_in_recipe_graph(self):
        graph = onto.get_knowledge_graph(
            cancellation_workflow.flowrep_recipe, include_a_box=False
        )
        cancellations = list(graph.objects(None, onto.BASE.cancels))
        self.assertEqual(len(cancellations), 2)
        self.assertTrue(any((c, RDF.object, EX.Color) in graph for c in cancellations))
        self.assertTrue(any((c, RDF.object, UNIT.M) in graph for c in cancellations))

    def test_cancels_rejects_non_self_subject(self):
        with self.assertRaisesRegex(ValueError, "cancels.*self"):
            onto.get_knowledge_graph(invalid_cancellation_workflow.flowrep_recipe)

    def test_cancels_requires_derivation_in_dict_metadata(self):
        with self.assertRaisesRegex(ValueError, "cancels.*requires.*derived_from"):
            onto.get_knowledge_graph(missing_derivation_workflow.flowrep_recipe)

    def test_derived_from_in_inputs(self):
        self.assertRaises(
            ValueError,
            onto.get_knowledge_graph,
            workflow_with_wrong_derived_from.flowrep_recipe,
        )

    def test_derived_from_and_with_and_without_uri(self):
        with self.assertWarnsRegex(
            UserWarning,
            "node itself does not have a URI",
        ):
            onto.get_knowledge_graph(
                workflow_with_derived_from_and_no_uri.flowrep_recipe
            )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="node itself does not have a URI")
            onto.get_knowledge_graph(
                workflow_with_derived_from_and_with_uri.flowrep_recipe
            )
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="node itself does not have a URI")
            onto.get_knowledge_graph(
                workflow_with_derived_from_and_with_no_uri_at_all.flowrep_recipe
            )
        self.assertRaises(
            ValueError,
            onto.get_knowledge_graph,
            workflow_with_wrong_derived_from_in_output.flowrep_recipe,
        )

    def test_for_each(self):
        recipe = loop_workflow.flowrep_recipe
        typed = {
            "for_each": onto.SNS.for_each_node,
            "distributor": onto.SNS.distributor_node,
            "collector": onto.SNS.collector_node,
        }
        for workflow in (recipe, fr.wfms.run_recipe(recipe)):
            g = onto.get_knowledge_graph(workflow, prefix="W")
            for name, cls in typed.items():
                subclasses = list(g.subjects(RDFS.subClassOf, cls))
                self.assertEqual(len(subclasses), 1, name)
                self.assertNotIn(
                    (subclasses[0], RDFS.subClassOf, onto.SNS.workflow_node), g
                )
        # one distributor, one collector and three bodies in the A-Box
        g = onto.get_knowledge_graph(
            fr.wfms.run_recipe(recipe), include_t_box=False, prefix="W"
        )
        body_class = onto.BASE["W_loop_workflow-for_each_0-body"]
        self.assertEqual(len(list(g.subjects(RDF.type, body_class))), 3)
        # precedes only ever links nodes to nodes
        for obj in g.objects(None, onto.SNS.precedes):
            self.assertNotIn("-inputs-", str(obj))
            self.assertNotIn("-outputs-", str(obj))


@fr.atomic
def cf_f(x):
    return x + 1


@fr.atomic
def cf_cond(x):
    return x < 5


@fr.atomic
def cf_body(x):
    return x + 2


@fr.atomic
def cf_after(x):
    return x * 2


@fr.workflow
def cf_wf_if(x):
    y = cf_f(x)
    if cf_cond(y):
        z = cf_f(y)
    else:
        z = cf_body(y)
    result = cf_after(z)
    return result


@fr.workflow
def cf_wf_elif(x):
    if cf_cond(x):
        y = cf_f(x)
    elif cf_cond(x):
        y = cf_body(x)
    else:
        y = cf_after(x)
    return y


@fr.workflow
def cf_wf_nested_if(x):
    if cf_cond(x):
        if cf_cond(x):
            y = cf_f(x)
        else:
            y = cf_body(x)
    else:
        y = cf_after(x)
    return y


@fr.workflow
def cf_wf_nested_elif(x):
    if cf_cond(x):
        y = cf_f(x)
    else:
        if cf_cond(x):
            y = cf_f(x)
        elif cf_cond(x):
            y = cf_body(x)
        else:
            y = cf_after(x)
    return y


@fr.workflow
def cf_wf_no_else(x):
    y = cf_f(x)
    if cf_cond(y):
        y = cf_body(y)
    result = cf_after(y)
    return result


@fr.workflow
def cf_wf_while(x):
    y = cf_f(x)
    while cf_cond(y):
        y = cf_body(y)
    result = cf_after(y)
    return result


class TestControlFlow(unittest.TestCase):
    @staticmethod
    def _kg(wf, **kwargs):
        data = fr.wfms.run_recipe(wf.flowrep_recipe, **kwargs)
        return onto.get_knowledge_graph(data, prefix="W")

    def _same_as_count(self, g):
        return len(list(g.triples((None, OWL.sameAs, None))))

    def _instances_of_kind(self, g, kind):
        classes = list(g.subjects(RDFS.subClassOf, kind))
        self.assertEqual(len(classes), 1)
        return list(g.subjects(RDF.type, classes[0]))

    def test_recipe_does_not_depend_on_execution(self):
        for wf in (cf_wf_if, cf_wf_no_else, cf_wf_while):
            recipe = onto.get_knowledge_graph(wf.flowrep_recipe, include_a_box=False)
            for x in ((1,) if wf is cf_wf_no_else else (1, 10)):
                data = fr.wfms.run_recipe(wf.flowrep_recipe, x=x)
                executed = onto.get_knowledge_graph(data, include_a_box=False)
                self.assertTrue(compare.isomorphic(recipe, executed), (wf, x))

            control_kind = (
                onto.SNS.while_node if wf is cf_wf_while else onto.SNS.if_else_node
            )
            parent = next(recipe.subjects(RDFS.subClassOf, control_kind))
            parts = list(recipe.objects(parent, onto.SNS.has_possible_part))
            self.assertGreaterEqual(len(parts), 2)
            self.assertIn(
                (onto.SNS.has_possible_part, RDF.type, OWL.AnnotationProperty), recipe
            )
            for restriction in recipe.objects(parent, RDFS.subClassOf):
                if (restriction, OWL.onProperty, onto.SNS.has_part) in recipe:
                    self.assertNotIn(
                        recipe.value(restriction, OWL.someValuesFrom), parts
                    )

    def test_only_executed_control_parts_are_instances(self):
        for x, if_count, else_count in ((1, 1, 0), (10, 0, 1)):
            g = self._kg(cf_wf_if, x=x)
            self.assertEqual(
                len(self._instances_of_kind(g, onto.SNS.condition_node)), 1
            )
            self.assertEqual(
                len(self._instances_of_kind(g, onto.SNS.if_node)), if_count
            )
            self.assertEqual(
                len(self._instances_of_kind(g, onto.SNS.else_node)), else_count
            )
        for x, condition_count, body_count in ((1, 3, 2), (10, 1, 0)):
            g = self._kg(cf_wf_while, x=x)
            self.assertEqual(
                len(self._instances_of_kind(g, onto.SNS.condition_node)),
                condition_count,
            )
            self.assertEqual(
                len(self._instances_of_kind(g, onto.SNS.body_node)), body_count
            )

    def test_selected_source_in_abox_only(self):
        examples = (
            (cf_wf_if, 1, "if_0-outputs-z", "if_0-body-outputs-z"),
            (cf_wf_if, 10, "if_0-outputs-z", "if_0-else_body-outputs-z"),
            (cf_wf_while, 1, "while_0-outputs-y", "while_0-body-outputs-y"),
            (cf_wf_while, 10, "while_0-outputs-y", "while_0-inputs-y"),
        )
        for wf, x, output, source in examples:
            data = fr.wfms.run_recipe(wf.flowrep_recipe, x=x)
            g = onto.get_knowledge_graph(data, prefix="W", include_t_box=False)
            prefix = f"W_{wf.__name__}-"
            output_port = next(g.subjects(RDF.type, onto.BASE[prefix + output]))
            output_data = g.value(output_port, onto.SNS.has_participant)
            sources = {
                g.value(port, onto.SNS.has_participant)
                for port in g.subjects(RDF.type, onto.BASE[prefix + source])
            }
            self.assertEqual(len(list(g.objects(output_data, OWL.sameAs))), 1)
            self.assertIn(g.value(output_data, OWL.sameAs), sources)
            self.assertFalse(list(g.triples((None, RDFS.subClassOf, None))))

    def test_control_flow_port_positions_are_class_annotations(self):
        for wf, control in ((cf_wf_if, "if_0"), (cf_wf_while, "while_0")):
            data = fr.wfms.run_recipe(wf.flowrep_recipe, x=1)
            graph = onto.get_knowledge_graph(data, prefix="W")
            for direction, port in (
                ("inputs", "y"),
                ("outputs", "z" if wf is cf_wf_if else "y"),
            ):
                cls = onto.BASE[f"W_{wf.__name__}-{control}-body-{direction}-{port}"]
                self.assertIn((cls, RDF.type, OWL.Class), graph)
                self.assertIsNone(graph.value(cls, onto.SNS.has_parameter_position))
                self.assertIn((cls, onto.SNS.parameter_position, Literal(0)), graph)
                self.assertIn(
                    (onto.SNS.parameter_position, RDF.type, OWL.AnnotationProperty),
                    graph,
                )
                instances = list(graph.subjects(RDF.type, cls))
                self.assertTrue(instances)
                self.assertNotIn(cls, instances)

    def test_elif_is_rejected(self):
        for wf in (cf_wf_elif, cf_wf_nested_elif):
            recipe = wf.flowrep_recipe
            for source in (recipe, fr.wfms.run_recipe(recipe, x=1)):
                with (
                    self.subTest(workflow=wf.__name__, source=type(source).__name__),
                    self.assertRaisesRegex(NotImplementedError, "elif.*not supported"),
                ):
                    onto.get_knowledge_graph(source)

    def test_single_if_case_has_unnumbered_recipe_parts(self):
        graph = onto.get_knowledge_graph(cf_wf_if.flowrep_recipe, prefix="W")
        for name, kind in (
            ("condition", onto.SNS.condition_node),
            ("body", onto.SNS.if_node),
            ("else_body", onto.SNS.else_node),
        ):
            self.assertIn(
                (onto.BASE[f"W_cf_wf_if-if_0-{name}"], RDFS.subClassOf, kind), graph
            )

    def test_single_if_preserves_conflicting_custom_branch_label(self):
        recipe = cf_wf_if.flowrep_recipe
        control = recipe.nodes["if_0"]
        old_else = control.else_case.label
        input_edges = {
            (
                fr.schemas.TargetHandle(node="body", port=target.port)
                if target.node == old_else
                else target
            ): source
            for target, source in control.input_edges.items()
        }
        output_edges = {
            target: [
                (
                    fr.schemas.SourceHandle(node="body", port=source.port)
                    if source.node == old_else
                    else source
                )
                for source in sources
            ]
            for target, sources in control.prospective_output_edges.items()
        }
        control = control.model_copy(
            update={
                "else_case": control.else_case.model_copy(update={"label": "body"}),
                "input_edges": input_edges,
                "prospective_output_edges": output_edges,
            }
        )
        recipe = recipe.model_copy(update={"nodes": recipe.nodes | {"if_0": control}})
        for x in (1, 10):
            g = onto.get_knowledge_graph(fr.wfms.run_recipe(recipe, x=x), prefix="W")
            self.assertEqual(kgf.kg2recipe(g), recipe)
            for name, kind in (
                ("body_0", onto.SNS.if_node),
                ("body", onto.SNS.else_node),
            ):
                self.assertIn(
                    (onto.BASE[f"W_cf_wf_if-if_0-{name}"], RDFS.subClassOf, kind), g
                )
                expected = int((x == 1) == (kind == onto.SNS.if_node))
                self.assertEqual(len(self._instances_of_kind(g, kind)), expected)

    def test_nested_if_is_supported(self):
        for x in (1, 10):
            g = self._kg(cf_wf_nested_if, x=x)
            self.assertEqual(
                len(list(g.subjects(RDFS.subClassOf, onto.SNS.if_else_node))), 2
            )
            self.assertTrue(onto.validate_values(g)[0])

    def _assert_downstream(self, g, wf, control, port, input_value, output_value):
        prefix = f"W_{wf.__name__}"

        def instance(name):
            nodes = list(g.subjects(RDF.type, onto.BASE[f"{prefix}-{name}"]))
            self.assertEqual(len(nodes), 1, name)
            return nodes[0]

        control_output = instance(f"{control}_0-outputs-{port}")
        downstream_input = instance("cf_after_0-inputs-x")
        downstream_output = instance("cf_after_0-outputs-output")
        workflow_output = instance("outputs-result")
        control_data = g.value(control_output, onto.SNS.has_participant)
        result_data = g.value(downstream_output, onto.SNS.has_participant)
        self.assertIsNotNone(control_data)
        self.assertIsNotNone(result_data)
        self.assertIn((downstream_input, onto.SNS.has_participant, control_data), g)
        self.assertIn((control_data, onto.SNS.has_value, Literal(input_value)), g)
        self.assertTrue(list(g.objects(control_data, OWL.sameAs)))
        self.assertIn((workflow_output, onto.SNS.has_participant, result_data), g)
        self.assertIn((result_data, onto.SNS.has_value, Literal(output_value)), g)

    def test_shared_class_references(self):
        g = self._kg(cf_wf_if, x=1)
        for cls in (
            onto.SNS.if_else_node,
            onto.SNS.condition_node,
            onto.SNS.if_node,
            onto.SNS.else_node,
        ):
            self.assertEqual(list(g.predicate_objects(cls)), [])
            self.assertTrue(list(g.subjects(RDFS.subClassOf, cls)))
        self.assertEqual(
            len(list(g.subjects(RDFS.subClassOf, onto.SNS.if_else_node))), 1
        )
        self.assertEqual(len(list(g.objects(None, OWL.equivalentClass))), 1)
        self.assertNotIn((onto.SNS.while_node, RDF.type, OWL.Class), g)

    def test_if_else(self):
        for x, input_value, output_value in ((1, 3, 6), (10, 13, 26)):
            g = self._kg(cf_wf_if, x=x)
            self.assertEqual(self._same_as_count(g), 1)
            self._assert_downstream(g, cf_wf_if, "if", "z", input_value, output_value)
            self.assertTrue(onto.validate_values(g)[0])

    def test_no_else(self):
        g = self._kg(cf_wf_no_else, x=1)
        self.assertEqual(self._same_as_count(g), 1)
        self._assert_downstream(g, cf_wf_no_else, "if", "y", 4, 8)
        self.assertTrue(onto.validate_values(g)[0])

    @unittest.expectedFailure
    def test_no_else_skipped(self):
        # flowrep does not currently pass the original value through a skipped if.
        g = self._kg(cf_wf_no_else, x=10)
        self._assert_downstream(g, cf_wf_no_else, "if", "y", 11, 22)
        self.assertTrue(onto.validate_values(g)[0])

    def test_while(self):
        no_iteration = self._kg(cf_wf_while, x=10)
        iterations = self._kg(cf_wf_while, x=1)
        self._assert_downstream(no_iteration, cf_wf_while, "while", "y", 11, 22)
        self._assert_downstream(iterations, cf_wf_while, "while", "y", 6, 12)
        for g in (no_iteration, iterations):
            for cls in (
                onto.SNS.while_node,
                onto.SNS.condition_node,
                onto.SNS.body_node,
            ):
                self.assertEqual(list(g.predicate_objects(cls)), [])
                self.assertTrue(list(g.subjects(RDFS.subClassOf, cls)))
            self.assertTrue(onto.validate_values(g)[0])
        self.assertGreater(
            self._same_as_count(iterations), self._same_as_count(no_iteration)
        )

    def test_unexecuted(self):
        for wf in (cf_wf_if, cf_wf_no_else, cf_wf_while):
            g = onto.get_knowledge_graph(wf.flowrep_recipe, prefix="W")
            self.assertTrue(onto.validate_values(g)[0])
            for kind in (
                onto.SNS.condition_node,
                onto.SNS.if_node,
                onto.SNS.else_node,
                onto.SNS.body_node,
            ):
                for cls in g.subjects(RDFS.subClassOf, kind):
                    self.assertFalse(list(g.subjects(RDF.type, cls)))


if __name__ == "__main__":
    unittest.main()
