import unittest

import flowrep as fr
from rdflib import RDFS, Graph, Literal, URIRef

from semantikon import flowrep_to_networkx as ftn
from semantikon import get_knowledge_graph, kg2recipe
from semantikon import kg_to_flowrep as kgf
from semantikon import ontology as onto
from tests.unit.test_ontology import (
    cf_cond,
    cf_f,
    cf_wf_if,
    cf_wf_nested_if,
    cf_wf_no_else,
    cf_wf_while,
)


def add_one(a):
    return a + 1


def add(x, y):
    return x + y


@fr.workflow
def add_more(x):
    y = add_one(x)
    z = add(x, y)
    return z


@fr.workflow
def zipped_loop(xs, ys, k):
    out = []
    for x, y in zip(xs, ys):
        p = add(x, y)
        q = add(p, k)
        out.append(q)
    return out


@fr.workflow
def nested_loop(xs, ys):
    out = []
    for x in xs:
        for y in ys:
            p = add(x, y)
            out.append(p)
    return out


@fr.workflow
def forwarding_loop(xs, k):
    out = []
    kept = []
    for x in xs:
        p = add(x, k)
        out.append(p)
        kept.append(x)
    return out, kept


@fr.workflow
def loop_with_if(xs):
    out = []
    for x in xs:
        if cf_cond(x):
            y = cf_f(x)
        else:
            y = add_one(x)
        out.append(y)
    return out


@fr.workflow
def if_with_multiple_outputs(x):
    if cf_cond(x):
        a = cf_f(x)
        b = add(x, x)
    else:
        a = add(x, x)
        b = cf_f(x)
    return a, b


@fr.workflow
def while_with_multiple_outputs(x):
    y = cf_f(x)
    while cf_cond(x):
        x = cf_f(x)
        y = cf_f(y)
    return x, y


@fr.workflow
def my_workflow(x=1, y=2):
    z = add_one(x)
    q = add_more(z)
    result = add(q, y)
    return result


def times_two(x):
    return x * 2


@fr.workflow
def multiply_by_two(x=2):
    result = times_two(x)
    return result


@fr.workflow
def double_via_constant(x):
    doubled = fr.std.mul(2, x)
    return doubled


@fr.workflow
def multiply_then_add(x, y):
    a = fr.std.mul(3, x)
    b = fr.std.mul(5, y)
    result = fr.std.add(a, b)
    return result


@fr.workflow
def weighted_sum(x, y, z):
    a = fr.std.mul(10, x)
    b = fr.std.mul(20, y)
    c = fr.std.mul(30, z)
    sum_ab = fr.std.add(a, b)
    result = fr.std.add(sum_ab, c)
    return result


class TestKgToFlowrep(unittest.TestCase):
    def test_round_trip_from_knowledge_graph(self):
        graph = get_knowledge_graph(my_workflow.flowrep_recipe)
        reconstructed = kg2recipe(graph)

        original_result = fr.tools.run_recipe(my_workflow.flowrep_recipe, x=3, y=5)
        converted_result = fr.tools.run_recipe(reconstructed, x=3, y=5)
        self.assertEqual(
            original_result.output_ports["result"].value,
            converted_result.output_ports["result"].value,
        )

    def test_requires_disambiguation_for_multiple_workflows(self):
        graph = get_knowledge_graph(my_workflow.flowrep_recipe)
        graph += get_knowledge_graph(multiply_by_two.flowrep_recipe, prefix="T")

        with self.assertRaisesRegex(ValueError, "multiple root workflows"):
            _ = kg2recipe(graph)

    def test_requires_t_box_information(self):
        graph = get_knowledge_graph(my_workflow.flowrep_recipe, include_t_box=False)
        with self.assertRaisesRegex(ValueError, "No workflow nodes found in graph"):
            _ = kg2recipe(graph)

    def test_identifier_and_label_fallbacks(self):
        graph = Graph()
        node = URIRef("http://example.org/node")

        self.assertEqual(kgf._identifier(graph, node), str(node))
        self.assertEqual(kgf._label(graph, node), str(node))

        graph.add((node, RDFS.label, Literal("my_label")))
        self.assertEqual(kgf._identifier(graph, node), "my_label")
        self.assertEqual(kgf._label(graph, node), "my_label")

        graph.add((node, kgf.SNS.local_identifier, Literal("my_identifier")))
        self.assertEqual(kgf._identifier(graph, node), "my_identifier")
        self.assertEqual(kgf._label(graph, node), "my_label")

    def test_add_io_nodes_error_paths(self):
        graph = get_knowledge_graph(my_workflow.flowrep_recipe)
        with self.assertRaisesRegex(ValueError, "Unknown workflow"):
            kg2recipe(graph, workflow_name=URIRef("http://example.org/node"))

    def test_kg2recipe_with_uriref_workflow_name(self):
        graph = get_knowledge_graph(my_workflow.flowrep_recipe)
        reconstructed = kg2recipe(graph, workflow_name="my_workflow")
        converted_result = fr.tools.run_recipe(reconstructed, x=3, y=5)
        self.assertEqual(converted_result.output_ports["result"].value, 14)

    def test_select_workflow_with_invalid_uriref(self):
        """Test that _select_workflow raises error for unknown URIRef."""
        graph = get_knowledge_graph(my_workflow.flowrep_recipe)
        with self.assertRaisesRegex(ValueError, "Unknown workflow"):
            kg2recipe(graph, workflow_name=URIRef("http://example.org/nonexistent"))

    def test_select_workflow_with_string_vs_uriref(self):
        """Test that string and URIRef selection produce same result."""
        graph = get_knowledge_graph(my_workflow.flowrep_recipe)
        reconstructed_from_string = kg2recipe(graph, workflow_name="my_workflow")
        reconstructed_from_uri = kg2recipe(
            graph,
            workflow_name=URIRef("http://pyiron.org/ontology/Wcfff5bb1_my_workflow"),
        )
        self.assertEqual(
            fr.tools.run_recipe(reconstructed_from_string, x=3, y=5)
            .output_ports["result"]
            .value,
            fr.tools.run_recipe(reconstructed_from_uri, x=3, y=5)
            .output_ports["result"]
            .value,
        )

    def test_kg_to_recipe_with_constants(self):
        """Test converting knowledge graph back to recipe with constants preserved."""
        graph = get_knowledge_graph(double_via_constant.flowrep_recipe)
        reconstructed = kg2recipe(graph)

        # Verify the reconstructed recipe has the constant node
        self.assertIn("constant_0", reconstructed.nodes)
        self.assertIsInstance(
            reconstructed.nodes["constant_0"], fr.schemas.ConstantRecipe
        )
        self.assertEqual(reconstructed.nodes["constant_0"].constant, 2)

    def test_kg_to_recipe_constant_execution(self):
        """Test that reconstructed recipe with constants executes correctly."""
        graph = get_knowledge_graph(double_via_constant.flowrep_recipe)
        reconstructed = kg2recipe(graph)

        # Execute both original and reconstructed
        original_result = fr.tools.run_recipe(double_via_constant.flowrep_recipe, x=5)
        reconstructed_result = fr.tools.run_recipe(reconstructed, x=5)

        # Compare results
        original_value = original_result.output_ports["doubled"].value
        reconstructed_value = reconstructed_result.output_ports["doubled"].value
        self.assertEqual(original_value, reconstructed_value)
        self.assertEqual(original_value, 10)

    def test_kg_to_recipe_multiple_constants(self):
        """Test knowledge graph round-trip with multiple constants."""
        graph = get_knowledge_graph(multiply_then_add.flowrep_recipe)
        reconstructed = kg2recipe(graph)

        # Verify the reconstructed recipe has the constant nodes
        self.assertIn("constant_0", reconstructed.nodes)
        self.assertIn("constant_1", reconstructed.nodes)
        self.assertIsInstance(
            reconstructed.nodes["constant_0"], fr.schemas.ConstantRecipe
        )
        self.assertIsInstance(
            reconstructed.nodes["constant_1"], fr.schemas.ConstantRecipe
        )

        const_values = {
            reconstructed.nodes["constant_0"].constant,
            reconstructed.nodes["constant_1"].constant,
        }
        self.assertEqual(const_values, {3, 5})

    def test_kg_to_recipe_multiple_constants_execution(self):
        """Test execution of reconstructed recipe with multiple constants."""
        graph = get_knowledge_graph(multiply_then_add.flowrep_recipe)
        reconstructed = kg2recipe(graph)

        # Execute with test values
        test_x, test_y = 2, 4
        expected = 3 * test_x + 5 * test_y  # 26

        original_result = fr.tools.run_recipe(
            multiply_then_add.flowrep_recipe, x=test_x, y=test_y
        )
        reconstructed_result = fr.tools.run_recipe(reconstructed, x=test_x, y=test_y)

        original_value = original_result.output_ports["result"].value
        reconstructed_value = reconstructed_result.output_ports["result"].value

        self.assertEqual(original_value, expected)
        self.assertEqual(reconstructed_value, expected)
        self.assertEqual(original_value, reconstructed_value)

    def test_kg_round_trip_preserves_constants(self):
        """Test that constants are preserved through KG->Recipe->KG round-trip."""
        graph1 = get_knowledge_graph(double_via_constant.flowrep_recipe)
        reconstructed = kg2recipe(graph1)
        graph2 = get_knowledge_graph(reconstructed)

        # Query both graphs for constants
        const_query = """\
        PREFIX owl: <http://www.w3.org/2002/07/owl#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX pmdco: <https://w3id.org/pmd/co/PMD_>

        SELECT ?value
        WHERE {
            ?subject a ?class .
            ?class rdfs:subClassOf ?restriction .
            ?restriction a owl:Restriction .
            ?restriction owl:onProperty pmdco:0000006 .
            ?restriction owl:hasValue ?value .
        }
        """

        constants_in_graph1 = sorted(
            [str(row.value) for row in graph1.query(const_query)]
        )
        constants_in_graph2 = sorted(
            [str(row.value) for row in graph2.query(const_query)]
        )

        # Both should have the same constants
        self.assertEqual(constants_in_graph1, constants_in_graph2)
        self.assertEqual(constants_in_graph1, ["2"])

    def test_kg_to_recipe_multiple_constants_round_trip(self):
        """Test multiple constants through full round-trip."""
        # First round-trip
        graph1 = get_knowledge_graph(weighted_sum.flowrep_recipe)
        reconstructed1 = kg2recipe(graph1)

        # Verify execution
        test_inputs = {"x": 1, "y": 2, "z": 3}
        expected = 10 * 1 + 20 * 2 + 30 * 3  # 140

        original_result = fr.tools.run_recipe(
            weighted_sum.flowrep_recipe, **test_inputs
        )
        reconstructed_result = fr.tools.run_recipe(reconstructed1, **test_inputs)

        original_value = original_result.output_ports["result"].value
        reconstructed_value = reconstructed_result.output_ports["result"].value

        self.assertEqual(original_value, expected)
        self.assertEqual(reconstructed_value, expected)

        # Second round-trip
        graph2 = get_knowledge_graph(reconstructed1)
        reconstructed2 = kg2recipe(graph2)

        # Verify second round-trip also works
        reconstructed2_result = fr.tools.run_recipe(reconstructed2, **test_inputs)
        reconstructed2_value = reconstructed2_result.output_ports["result"].value

        self.assertEqual(reconstructed2_value, expected)

    def test_ensure_workflow_name(self):
        graph = Graph()
        uri_to_node = kgf._uri_to_node_names(graph)
        self.assertRaises(ValueError, kgf._ensure_workflow_name, uri_to_node)
        result_1 = fr.tools.run_recipe(multiply_then_add.flowrep_recipe, x=0, y=1)
        graph = get_knowledge_graph(result_1)
        self.assertRaises(
            ValueError, kgf._ensure_workflow_name, uri_to_node, "unknown_workflow"
        )
        uri_to_node = kgf._uri_to_node_names(graph)
        self.assertEqual(
            kgf._ensure_workflow_name(uri_to_node),
            onto.BASE["Wbcedc6be_multiply_then_add"],
        )
        self.assertEqual(
            kgf._ensure_workflow_name(uri_to_node, "multiply_then_add"),
            onto.BASE["Wbcedc6be_multiply_then_add"],
        )
        uri_to_node = kgf._uri_to_node_names(graph)
        result_2 = fr.tools.run_recipe(multiply_then_add.flowrep_recipe, x=1, y=2)
        graph += get_knowledge_graph(result_2, prefix="something")
        uri_to_node = kgf._uri_to_node_names(graph)
        self.assertRaises(ValueError, kgf._ensure_workflow_name, uri_to_node)
        self.assertRaises(
            ValueError, kgf._ensure_workflow_name, uri_to_node, "multiply_then_add"
        )
        self.assertEqual(
            kgf._ensure_workflow_name(
                uri_to_node, onto.BASE["Wbcedc6be_multiply_then_add"]
            ),
            onto.BASE["Wbcedc6be_multiply_then_add"],
        )
        self.assertRaises(
            ValueError, kgf._ensure_workflow_name, uri_to_node, "unknown_workflow"
        )

    def test_for_each_round_trip(self):
        cases = [
            (zipped_loop, {"xs": [1, 2], "ys": [3, 4], "k": 2}),
            (forwarding_loop, {"xs": [1, 2], "k": 3}),
        ]
        for workflow, inputs in cases:
            recipe = workflow.flowrep_recipe
            executed = fr.wfms.run_recipe(recipe, **inputs)
            for source in (recipe, executed):
                with self.subTest(
                    workflow=workflow.__name__, executed=source is executed
                ):
                    graph = get_knowledge_graph(source, prefix="W")
                    self.assertEqual(kg2recipe(graph), recipe)

    def test_control_flow_round_trip(self):
        for workflow in (
            cf_wf_if,
            cf_wf_no_else,
            cf_wf_while,
            cf_wf_nested_if,
            if_with_multiple_outputs,
            while_with_multiple_outputs,
        ):
            recipe = workflow.flowrep_recipe
            sources = [recipe, fr.wfms.run_recipe(recipe, x=1)]
            if workflow is not cf_wf_no_else:
                sources.append(fr.wfms.run_recipe(recipe, x=10))
            for source in sources:
                for include_a_box in (False, True):
                    with self.subTest(
                        workflow=workflow.__name__,
                        source=type(source).__name__,
                        include_a_box=include_a_box,
                    ):
                        graph = get_knowledge_graph(
                            source, prefix="W", include_a_box=include_a_box
                        )
                        graph = Graph().parse(data=graph.serialize(format="turtle"))
                        reconstructed = kg2recipe(graph)
                        self.assertEqual(reconstructed, recipe)
                        for x in ((1,) if workflow is cf_wf_no_else else (1, 10)):
                            original = fr.wfms.run_recipe(recipe, x=x)
                            result = fr.wfms.run_recipe(reconstructed, x=x)
                            self.assertEqual(
                                {
                                    name: port.value
                                    for name, port in original.output_ports.items()
                                },
                                {
                                    name: port.value
                                    for name, port in result.output_ports.items()
                                },
                            )

    def test_control_flow_inside_for_each(self):
        recipe = loop_with_if.flowrep_recipe
        execution = fr.wfms.run_recipe(recipe, xs=[1, 10])
        for source in (recipe, execution):
            graph = get_knowledge_graph(source, include_a_box=False, prefix="W")
            reconstructed = kg2recipe(graph)
            self.assertEqual(reconstructed, recipe)
            self.assertEqual(
                fr.wfms.run_recipe(reconstructed, xs=[1, 10]).output_ports["out"].value,
                execution.output_ports["out"].value,
            )

    def test_control_flow_preserves_case_metadata_and_source_order(self):
        recipe = cf_wf_if.flowrep_recipe
        control = recipe.nodes["if_0"]
        case = control.cases[0].model_copy(update={"condition_output": "output_0"})
        output_edges = {
            target: list(reversed(sources))
            for target, sources in control.prospective_output_edges.items()
        }
        control = control.model_copy(
            update={
                "cases": [case],
                "description": "A conditional",
                "prospective_output_edges": output_edges,
            }
        )
        recipe = recipe.model_copy(update={"nodes": recipe.nodes | {"if_0": control}})
        graph = get_knowledge_graph(recipe, include_a_box=False, prefix="W")
        self.assertEqual(kg2recipe(graph), recipe)
        other = cf_wf_if.flowrep_recipe
        graph += get_knowledge_graph(other, include_a_box=False, prefix="T")
        self.assertEqual(kg2recipe(graph, onto.BASE["W_cf_wf_if"]), recipe)
        self.assertEqual(kg2recipe(graph, onto.BASE["T_cf_wf_if"]), other)

    def test_control_flow_recipe_metadata_changes_generated_namespaces(self):
        recipe = cf_wf_if.flowrep_recipe
        control = recipe.nodes["if_0"]
        reversed_control = control.model_copy(
            update={
                "prospective_output_edges": {
                    target: list(reversed(sources))
                    for target, sources in control.prospective_output_edges.items()
                }
            }
        )
        other = recipe.model_copy(
            update={"nodes": recipe.nodes | {"if_0": reversed_control}}
        )
        first = ftn.serialize_instance_to_networkx(fr.wfms.run_recipe(recipe, x=1))
        second = ftn.serialize_instance_to_networkx(fr.wfms.run_recipe(other, x=1))
        self.assertNotEqual(first.t_ns, second.t_ns)
        self.assertNotEqual(first.a_ns, second.a_ns)

    def test_control_flow_with_atomic_and_constant_branches(self):
        condition = fr.schemas.LabeledRecipe(
            label="check", recipe=cf_cond.flowrep_recipe
        )
        body = fr.schemas.LabeledRecipe(label="yes", recipe=cf_f.flowrep_recipe)
        otherwise = fr.schemas.LabeledRecipe(
            label="no", recipe=fr.schemas.ConstantRecipe(constant=42)
        )
        control = fr.schemas.IfRecipe(
            inputs=["x"],
            outputs=["result"],
            cases=[fr.schemas.ConditionalCase(condition=condition, body=body)],
            else_case=otherwise,
            input_edges={
                fr.schemas.TargetHandle(node="check", port="x"): fr.schemas.InputSource(
                    port="x"
                ),
                fr.schemas.TargetHandle(node="yes", port="x"): fr.schemas.InputSource(
                    port="x"
                ),
            },
            prospective_output_edges={
                fr.schemas.OutputTarget(port="result"): [
                    fr.schemas.SourceHandle(node="yes", port="output_0"),
                    fr.schemas.SourceHandle(node="no", port="constant"),
                ]
            },
        )
        recipe = fr.schemas.WorkflowRecipe(
            inputs=["x"],
            outputs=["result"],
            nodes={"choose": control},
            input_edges={
                fr.schemas.TargetHandle(
                    node="choose", port="x"
                ): fr.schemas.InputSource(port="x")
            },
            edges={},
            output_edges={
                fr.schemas.OutputTarget(port="result"): fr.schemas.SourceHandle(
                    node="choose", port="result"
                )
            },
        )
        nested = control.model_copy(
            update={
                "cases": [
                    fr.schemas.ConditionalCase(
                        condition=condition,
                        body=fr.schemas.LabeledRecipe(label="yes", recipe=control),
                    )
                ],
                "prospective_output_edges": {
                    fr.schemas.OutputTarget(port="result"): [
                        fr.schemas.SourceHandle(node="yes", port="result"),
                        fr.schemas.SourceHandle(node="no", port="constant"),
                    ]
                },
            }
        )
        nested_recipe = recipe.model_copy(update={"nodes": {"choose": nested}})
        for original in (recipe, nested_recipe):
            for x in (1, 10):
                execution = fr.wfms.run_recipe(original, x=x)
                graph = get_knowledge_graph(execution, include_a_box=False, prefix="W")
                reconstructed = kg2recipe(graph)
                self.assertEqual(reconstructed, original)
                self.assertEqual(
                    fr.wfms.run_recipe(reconstructed, x=x).output_ports["result"].value,
                    execution.output_ports["result"].value,
                )

    def test_control_flow_without_recipe_metadata_fails_clearly(self):
        graph = get_knowledge_graph(cf_wf_if.flowrep_recipe, prefix="W")
        graph.remove((None, onto.SNS.recipe_structure, None))
        with self.assertRaisesRegex(
            ValueError, "Control-flow recipe metadata is missing"
        ):
            kg2recipe(graph)

    def test_while_with_atomic_body_and_single_output_label(self):
        condition = fr.schemas.LabeledRecipe(
            label="check", recipe=cf_cond.flowrep_recipe
        )
        body = fr.schemas.LabeledRecipe(label="step", recipe=cf_f.flowrep_recipe)
        loop = fr.schemas.WhileRecipe(
            inputs=["n"],
            outputs=["n"],
            case=fr.schemas.ConditionalCase(
                condition=condition, body=body, condition_output="output_0"
            ),
            input_edges={
                fr.schemas.TargetHandle(node="check", port="x"): fr.schemas.InputSource(
                    port="n"
                ),
                fr.schemas.TargetHandle(node="step", port="x"): fr.schemas.InputSource(
                    port="n"
                ),
            },
            output_edges={
                fr.schemas.OutputTarget(port="n"): fr.schemas.SourceHandle(
                    node="step", port="output_0"
                )
            },
        )
        recipe = fr.schemas.WorkflowRecipe(
            inputs=["n"],
            outputs=["result"],
            nodes={"loop": loop},
            input_edges={
                fr.schemas.TargetHandle(node="loop", port="n"): fr.schemas.InputSource(
                    port="n"
                )
            },
            edges={},
            output_edges={
                fr.schemas.OutputTarget(port="result"): fr.schemas.SourceHandle(
                    node="loop", port="n"
                )
            },
        )
        for n in (1, 10):
            executed = fr.wfms.run_recipe(recipe, n=n)
            graph = get_knowledge_graph(executed, include_a_box=False, prefix="W")
            reconstructed = kg2recipe(graph)
            self.assertEqual(reconstructed, recipe)
            self.assertEqual(
                fr.wfms.run_recipe(reconstructed, n=n).output_ports["result"].value,
                executed.output_ports["result"].value,
            )

    def test_for_each_round_trip_with_legacy_positions(self):
        recipe = zipped_loop.flowrep_recipe
        graph = get_knowledge_graph(recipe, prefix="W")
        positions = list(graph.subject_objects(onto.SNS.parameter_position))
        self.assertTrue(positions)
        for cls, position in positions:
            graph.remove((cls, onto.SNS.parameter_position, position))
            graph.add((cls, onto.SNS.has_parameter_position, position))
        self.assertEqual(kg2recipe(graph), recipe)

    def test_multiple_nested_ports_raise(self):
        with self.assertRaises(NotImplementedError):
            get_knowledge_graph(nested_loop.flowrep_recipe, prefix="W")

    def test_for_each_port_check_reports_unsupported_modes(self):
        reported = []
        for nested, zipped in (
            (["x", "y"], []),
            (["x"], ["y"]),
            ([], ["x"]),
        ):
            ftn._check_for_each_ports(nested, zipped, reported.append)

        for nested, zipped in (
            (["x"], []),
            ([], ["x", "y"]),
            ([], []),
        ):
            ftn._check_for_each_ports(nested, zipped, reported.append)

        self.assertEqual(
            reported,
            [
                "Nested ports are only supported as the single iterated port",
                "Nested ports are only supported as the single iterated port",
                "A single iterated port must be given as a nested port",
            ],
        )

    def test_for_each_shared_input_round_trip(self):
        body_label = "body"
        for_each = fr.schemas.ForEachRecipe(
            inputs=["xs"],
            outputs=["result"],
            body_node=fr.schemas.LabeledRecipe(
                label=body_label, recipe=my_workflow.flowrep_recipe
            ),
            input_edges={
                fr.schemas.TargetHandle(
                    node=body_label, port="x"
                ): fr.schemas.InputSource(port="xs"),
                fr.schemas.TargetHandle(
                    node=body_label, port="y"
                ): fr.schemas.InputSource(port="xs"),
            },
            output_edges={
                fr.schemas.OutputTarget(port="result"): fr.schemas.SourceHandle(
                    node=body_label, port="result"
                )
            },
            zipped_ports=["y", "x"],
        )
        recipe = fr.schemas.WorkflowRecipe(
            inputs=["xs"],
            outputs=["result"],
            nodes={"loop": for_each},
            input_edges={
                fr.schemas.TargetHandle(node="loop", port="xs"): fr.schemas.InputSource(
                    port="xs"
                )
            },
            edges={},
            output_edges={
                fr.schemas.OutputTarget(port="result"): fr.schemas.SourceHandle(
                    node="loop", port="result"
                )
            },
        )

        graph = get_knowledge_graph(recipe, prefix="W")
        self.assertEqual(kg2recipe(graph), recipe)


if __name__ == "__main__":
    unittest.main()

    def test_for_each_nested_round_trip(self):
        body_label = "body"
        for_each = fr.schemas.ForEachRecipe(
            inputs=["xs"],
            outputs=["result"],
            body_node=fr.schemas.LabeledRecipe(
                label=body_label, recipe=my_workflow.flowrep_recipe
            ),
            input_edges={
                fr.schemas.TargetHandle(
                    node=body_label, port="x"
                ): fr.schemas.InputSource(port="xs"),
                fr.schemas.TargetHandle(
                    node=body_label, port="y"
                ): fr.schemas.InputSource(port="xs"),
            },
            output_edges={
                fr.schemas.OutputTarget(port="result"): fr.schemas.SourceHandle(
                    node=body_label, port="result"
                )
            },
            nested_ports=["y"],
        )
        recipe = fr.schemas.WorkflowRecipe(
            inputs=["xs"],
            outputs=["result"],
            nodes={"loop": for_each},
            input_edges={
                fr.schemas.TargetHandle(node="loop", port="xs"): fr.schemas.InputSource(
                    port="xs"
                )
            },
            edges={},
            output_edges={
                fr.schemas.OutputTarget(port="result"): fr.schemas.SourceHandle(
                    node="loop", port="result"
                )
            },
        )

        graph = get_knowledge_graph(recipe, prefix="W")
        self.assertEqual(kg2recipe(graph), recipe)


if __name__ == "__main__":
    unittest.main()

    def test_unsupported_iterated_ports_raise(self):
        body_label = "body"
        cases = [
            {"nested_ports": ["y"], "zipped_ports": ["x"]},
            {"zipped_ports": ["x"]},
        ]
        for ports in cases:
            with self.subTest(**ports):
                self._assert_for_each_raises(body_label, ports)

    def _assert_for_each_raises(self, body_label, ports):
        for_each = fr.schemas.ForEachRecipe(
            inputs=["xs"],
            outputs=["result"],
            body_node=fr.schemas.LabeledRecipe(
                label=body_label, recipe=my_workflow.flowrep_recipe
            ),
            input_edges={
                fr.schemas.TargetHandle(
                    node=body_label, port="x"
                ): fr.schemas.InputSource(port="xs"),
                fr.schemas.TargetHandle(
                    node=body_label, port="y"
                ): fr.schemas.InputSource(port="xs"),
            },
            output_edges={
                fr.schemas.OutputTarget(port="result"): fr.schemas.SourceHandle(
                    node=body_label, port="result"
                )
            },
            **ports,
        )
        recipe = fr.schemas.WorkflowRecipe(
            inputs=["xs"],
            outputs=["result"],
            nodes={"loop": for_each},
            input_edges={
                fr.schemas.TargetHandle(node="loop", port="xs"): fr.schemas.InputSource(
                    port="xs"
                )
            },
            edges={},
            output_edges={
                fr.schemas.OutputTarget(port="result"): fr.schemas.SourceHandle(
                    node="loop", port="result"
                )
            },
        )

        with self.assertRaises(NotImplementedError):
            get_knowledge_graph(recipe, prefix="W")


if __name__ == "__main__":
    unittest.main()
