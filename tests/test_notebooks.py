"""Exercise the self-contained notebooks with temporary data and mocked HTTP."""
import ast
from collections import Counter
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def definitions(name):
    """Load real notebook definitions, never its input, network or plot cells."""
    notebook = nbformat.read(ROOT / name, as_version=4)
    nbformat.validate(notebook)
    namespace = {"__name__": "notebook_test"}
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        selected = []
        for node in ast.parse(cell.source).body:
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
                selected.append(node)
            elif isinstance(node, ast.Assign):
                try:
                    ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                selected.append(node)
        exec(compile(ast.Module(body=selected, type_ignores=[]), f"{name}:cell{index}", "exec"), namespace)
    return namespace


def evaluation_namespace():
    import matplotlib
    matplotlib.use("Agg")
    return definitions("task_evaluate.ipynb")


def check_layout(case, name):
    notebook = nbformat.read(ROOT / name, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        case.assertNotIn("sys.path", cell.source)
        for node in ast.walk(ast.parse(cell.source)):
            modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                case.assertEqual(node.level, 0)
                modules = [node.module or ""]
            for module in modules:
                first = module.split(".")[0]
                case.assertFalse((ROOT / f"{first}.py").exists(), module)
                case.assertFalse((ROOT / first / "__init__.py").exists(), module)


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def synthetic_gold():
    rows = []
    for number, group in enumerate(("Synthetic_alpha", "Synthetic_beta"), 1):
        source, target = f"http://www.wikidata.org/entity/Q{number * 2}", f"http://www.wikidata.org/entity/Q{number * 2 + 1}"
        label = "http://www.w3.org/2000/01/rdf-schema#label"
        rdf = f'<{source}> <urn:hasPart> <{target}> .\n<{source}> <{label}> "Source {number}"@en .\n<{target}> <{label}> "Target {number}"@en .'
        for candidate, (central, neighbor, text) in enumerate(((source, target, f"Target {number}"), (target, source, f"Source {number}")), 1):
            queries = [
                ("entities", f"SELECT ?answer WHERE {{ <{neighbor}> <{label}> ?answer }}", f'"{text}"@en'),
                ("predicates", f"SELECT ?answer WHERE {{ <{source}> ?answer <{target}> }}", "<urn:hasPart>"),
                ("id", f"SELECT ?answer WHERE {{ VALUES ?answer {{ <{central}> }} FILTER EXISTS {{ {{ ?answer ?p ?o }} UNION {{ ?s ?p ?answer }} }} }}", f"<{central}>"),
            ]
            for suffix, (kind, query, answer) in enumerate(queries, 1):
                rows.append({"identifier": f"{group}_{candidate:02d}_{suffix:02d}",
                             "text": f'Source {number}, "quoted".\nTarget {number}.', "rdf": rdf,
                             "question": f"Synthetic {kind}", "sparql": query,
                             "sparql_type": kind, "result": json.dumps([answer])})
    return rows


class Response:
    ok, status_code, reason, text = True, 200, "OK", ""

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = definitions("create.ipynb")

    def services(self, directory):
        return {f"kg_{letter}": {"mode": mode, "url": f"http://{mode}.invalid",
                                 "output": directory / f"kg_{letter}_rdf.csv"}
                for letter, mode in zip("abc", ("prompt", "ontology", "hybrid"))}

    def test_layout_portability_and_graph_grouping(self):
        check_layout(self, "create.ipynb")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "create.ipynb").touch()
            with patch("pathlib.Path.cwd", return_value=root):
                self.assertEqual(self.ns["notebook_directory"](), root)
            rows = synthetic_gold()
            path = root / "gold.csv"
            write_csv(path, rows)
            grouped = self.ns["load_generation_rows"](path)
            self.assertEqual([r["identifier"] for r in grouped], ["Synthetic_alpha", "Synthetic_beta"])
            self.assertEqual(grouped[0]["description"], rows[0]["text"])
            rows[1]["text"] = "Conflicting description"
            write_csv(path, rows)
            with self.assertRaisesRegex(ValueError, "Inconsistent texts"):
                self.ns["load_generation_rows"](path)

    def test_generation_checkpoints_resume_only_missing_graphs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gold = root / "gold.csv"
            raw = synthetic_gold()
            write_csv(gold, raw)
            before = gold.read_bytes()
            rows, services = self.ns["load_generation_rows"](gold), self.services(root)
            by_text = {r["text"]: r["rdf"] for r in raw}
            failed = False

            def post(url, **kwargs):
                nonlocal failed
                payload = kwargs["json"]
                option = "max_processing_seconds" if "hybrid" in url else "max_rdf_attempts"
                self.assertEqual(set(payload), {"text", option})
                if "ontology" in url and "Source 2" in payload["text"] and not failed:
                    failed = True
                    raise RuntimeError("Synthetic failure")
                return Response({"rdf": by_text[payload["text"]]})

            with patch.dict(os.environ, {}, clear=True), patch("requests.post", side_effect=post) as http, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(len(self.ns["generate_datasets"](rows, services)), 1)
                missing = self.ns["missing_graphs"](rows, services)
                self.assertEqual(missing, {"kg_b": ["Synthetic_beta"]})
                with self.assertRaisesRegex(RuntimeError, "Incomplete generation"):
                    self.ns["require_complete"](missing)
                self.assertEqual(http.call_count, 6)
                self.assertEqual(self.ns["generate_datasets"](rows, services), [])
                self.assertEqual(http.call_count, 7)
                self.ns["require_complete"](self.ns["missing_graphs"](rows, services))
                self.ns["generate_datasets"](rows, services)
                self.assertEqual(http.call_count, 7)
            self.assertEqual(gold.read_bytes(), before)
            self.assertTrue(all(len(csv_rows(service["output"])) == 2 for service in services.values()))

    def test_invalid_responses_and_fail_fast_do_not_write_failed_graphs(self):
        service = {"mode": "prompt", "url": "http://prompt.invalid"}
        for payload in (None, [], {"rdf": None}, {"rdf": True}, {"rdf": " "}, {"kg": "wrong field"}):
            with self.subTest(payload=payload), patch("requests.post", return_value=Response(payload)):
                with self.assertRaisesRegex(ValueError, "JSON object|nonempty 'rdf'"):
                    self.ns["request_rdf"](service, "Text")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            services = self.services(root)
            rows = [{"identifier": "First", "description": "First"}, {"identifier": "Second", "description": "Second"}]
            with patch("requests.post", side_effect=[Response({"rdf": "<urn:s> <urn:p> <urn:o> ."}), RuntimeError("Stopped")]) as http, contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "Stopped"):
                    self.ns["generate_datasets"](rows, services, fail_fast=True)
            self.assertEqual(http.call_count, 2)
            self.assertEqual([r["identifier"] for r in csv_rows(services["kg_a"]["output"])], ["First"])
            self.assertFalse(services["kg_b"]["output"].exists())


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = evaluation_namespace()

    def test_layout_six_separate_paths_and_overwrite_guards(self):
        check_layout(self, "task_evaluate.ipynb")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.ns["ANALYZE_DIR"] = root
            env = {"KG_A_RDF_CSV": str(root / "ignored.csv"), "QWEN_KG_B_QUERY_CSV": str(root / "custom.csv")}
            with patch.dict(os.environ, env, clear=True):
                inputs = {f"{f}/{p}": self.ns["evaluation_csv"](f, p, "RDF") for f in self.ns["MODEL_FAMILIES"] for p in self.ns["PIPELINES"]}
                queries = {f"{f}/{p}": self.ns["evaluation_csv"](f, p, "QUERY") for f in self.ns["MODEL_FAMILIES"] for p in self.ns["PIPELINES"]}
                outputs = {key: path.with_name("metrics.csv") for key, path in inputs.items()}
            self.assertEqual(len(inputs), 6)
            self.assertEqual(inputs["llama/kg_a"], root / "llama/kg_a_rdf.csv")
            self.assertEqual(queries["qwen/kg_b"], root / "custom.csv")
            outputs = {key: path.with_name(path.stem.replace("rdf", "evaluate") + ".csv") for key, path in inputs.items()}
            self.ns["validate_evaluation_paths"](root / "gold.csv", inputs, queries, outputs)
            outputs["qwen/kg_c"] = inputs["llama/kg_a"]
            with self.assertRaisesRegex(ValueError, "distinct|overwrite"):
                self.ns["validate_evaluation_paths"](root / "gold.csv", inputs, queries, outputs)

    def test_each_plot_cell_renders_one_chart_and_one_pipeline(self):
        notebook = nbformat.read(ROOT / "task_evaluate.ipynb", as_version=4)
        chart_cells = []
        for cell in notebook.cells:
            if cell.cell_type != "code" or cell.source.startswith("def "):
                continue
            tree = ast.parse(cell.source)
            calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id.startswith("plot_")]
            if calls:
                self.assertEqual(len(calls), 1)
                self.assertFalse(any(isinstance(node, (ast.For, ast.While)) for node in ast.walk(tree)))
                chart_cells.append(cell)
        self.assertEqual(len(chart_cells), 20)
        rows = [{"pipeline": pipeline, "label": "F1", "llama": value, "qwen": value + .1}
                for pipeline, value in (("kg_a", .1), ("kg_b", .4), ("kg_c", .8))]
        figures = []
        with patch.object(self.ns["plt"], "show", side_effect=lambda: figures.append(self.ns["plt"].gcf())):
            self.ns["plot_model_comparison"](rows, "Models", "kg_b")
        self.assertEqual(len(figures), 1)
        self.assertEqual(len(figures[0].axes), 1)
        axis = figures[0].axes[0]
        self.assertEqual(axis.get_title(), "KG_B")
        self.assertEqual([bar.get_width() for bar in axis.patches], [.4, .5])
        self.assertTrue(axis.yaxis_inverted())

    def test_exact_terms_and_identifier_presence_use_the_full_graph(self):
        metrics = self.ns["answer_metrics"]
        self.assertAlmostEqual(metrics(["a", "b"], ["b", "c", "d"])["answer_f1"], .4)
        self.assertEqual(metrics(["a", "a"], ["a"])["answer_f1"], 1.)
        for left, right in [('"house"@en', '"house"@pt'), ('"House"@en', '"house"@en'), ("<urn:hasPart>", "<urn:has_part>")]:
            self.assertEqual(metrics([left], [right])["matched_answer_count"], 0)
        question = self.ns["question_from_row"](synthetic_gold()[2], "synthetic")
        iri = json.loads(synthetic_gold()[2]["result"])[0]
        cases = [(f'{iri} <urn:description> "Only a literal property" .', True),
                 (f'<urn:x> a {iri} .', True), ('<urn:x> <urn:id> "Q2" .', False)]
        for turtle, present in cases:
            graph = self.ns["Graph"]().parse(data=turtle, format="turtle")
            result = self.ns["execute_query"](graph, question)
            self.assertEqual(json.loads(result["actual_answer"]), [iri] if present else [])
            self.assertEqual(result["error"], "")

    def test_six_jobs_preserve_gold_missing_denominators_and_five_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            golden = synthetic_gold()
            gold = root / "gold.csv"
            write_csv(gold, golden)
            protected = {gold: gold.read_bytes()}
            questions = self.ns["load_reference_questions"](gold, "synthetic")
            graphs = {r["identifier"].rsplit("_", 2)[0]: r["rdf"] for r in golden}
            dimensions = self.ns["HEARTBEAT_DIMENSIONS"]
            self.assertEqual(set(dimensions), {"accuracy", "consistency", "conciseness", "understandability", "interpretability"})
            outcomes, inputs, details, metrics = {}, {}, {}, {}
            for family in self.ns["MODEL_FAMILIES"]:
                for pipeline in self.ns["PIPELINES"]:
                    key, rows = f"{family}/{pipeline}", []
                    for number, (identifier, rdf) in enumerate(graphs.items()):
                        if key == "qwen/kg_a" and number == 1:
                            continue
                        if key == "qwen/kg_b":
                            rdf = rdf.replace(f'"Source {number + 1}"@en', '"Different source"@en').replace(f'"Target {number + 1}"@en', '"Different target"@en')
                        rdf += f'\n<urn:job> <urn:name> "{key}" .'
                        if key == "llama/kg_b" and number == 1:
                            rdf = "Invalid Turtle"
                        rows.append({"identifier": identifier, "rdf": rdf, "creation_duration_seconds": "3"})
                        if rdf != "Invalid Turtle":
                            outcomes[rdf] = None if key == "qwen/kg_c" else ((.2, .8)[number] if family == "llama" else .6)
                    path = root / family / f"{pipeline}_rdf.csv"
                    write_csv(path, rows)
                    protected[path] = path.read_bytes()
                    inputs[key] = path
            calls = []

            def heartbeat(url, **kwargs):
                self.assertTrue(url.endswith("/knowledge_graph/evaluate-turtle"))
                rdf = kwargs["data"].decode("utf8")
                self.assertIn(rdf, outcomes)
                calls.append(rdf)
                score = outcomes[rdf]
                if score is None:
                    raise RuntimeError("Synthetic intrinsic failure")
                return Response({"score": score * 100, "normalized_score": score,
                                 "dimension_scores": {field: .3 for field in dimensions}})

            with patch("requests.post", side_effect=heartbeat):
                for key, path in inputs.items():
                    output = path.with_name(path.stem.replace("rdf", "evaluate") + ".csv")
                    query = path.with_name(path.stem.replace("rdf", "query") + ".csv")
                    _, details[key] = self.ns["evaluate_pipeline"](key, path, output, questions, "http://heartbeat.invalid", 30, query_output_path=query)
                    metrics[key] = csv_rows(output)[0]
                    exported = csv_rows(query)
                    self.assertEqual([r["query"] for r in exported], [r["sparql"] for r in golden])
                    self.assertEqual([json.loads(r["expected_result"]) for r in exported], [json.loads(r["result"]) for r in golden])
            self.assertEqual(Counter(calls), Counter({rdf: 1 for rdf in outcomes}))
            for path, before in protected.items():
                self.assertEqual(path.read_bytes(), before)
            for row in metrics.values():
                self.assertEqual(int(row["planned_queries"]), 12)
                self.assertEqual({key for key in row if key.startswith("kgheartbeat_dimension_")}, {"kgheartbeat_dimension_" + d for d in dimensions})
                self.assertNotIn("interlinking", json.dumps(row))
                self.assertNotIn("licensing", json.dumps(row))
            for key in ("qwen/kg_a", "llama/kg_b"):
                self.assertEqual(float(metrics[key]["coverage"]), .5)
                self.assertEqual(float(metrics[key]["macro_f1"]), .5)
                self.assertEqual(int(metrics[key]["id_evaluated_queries"]), 2)
            self.assertAlmostEqual(float(metrics["qwen/kg_b"]["macro_f1"]), 2 / 3)
            self.assertEqual(int(metrics["llama/kg_b"]["query_error_count"]), 6)
            self.assertEqual(float(metrics["llama/kg_a"]["kgheartbeat_normalized_score"]), .5)
            self.assertEqual(metrics["qwen/kg_c"]["kgheartbeat_normalized_score"], "")
            analysis = self.ns["prepare_results_analysis"](details, metrics, questions)
            intrinsic = {r["kg"]: r for r in analysis["intrinsic"]}
            self.assertEqual(intrinsic["qwen/kg_a"]["scored"], 1)
            self.assertIsNone(intrinsic["qwen/kg_c"]["kgheartbeat_normalized_score"])
            self.assertEqual(intrinsic["qwen/kg_c"]["kgheartbeat_dimension_accuracy_count"], 0)

    def test_macro_f1_weights_planned_queries_not_query_types(self):
        questions = [{"identifier": f"q{i}", "query_type": "entity" if i == 0 else "predicate", "graph_identifier": "g", "expected": ["x"]} for i in range(4)]
        row = {**questions[0], "expected_answer": '["x"]', **self.ns["query_result"](["x"], questions[0], .1)}
        complete = self.ns["complete_analysis_rows"]([row], questions)
        scores = self.ns["answer_summary"](complete)
        self.assertEqual(scores["macro_f1"], .25)
        self.assertEqual(scores["false_negatives"], 3)

    def test_model_comparison_keeps_pipeline_counts_nulls_and_units(self):
        rows = [{"kg": f"{family}/{pipeline}", "value": 0. if family == "llama" else (.4 if pipeline != "kg_c" else None), "count": 2 if family == "llama" else (1 if pipeline != "kg_c" else 0)}
                for family in self.ns["MODEL_FAMILIES"] for pipeline in self.ns["PIPELINES"]]
        compared = self.ns["compare_model_metric"](rows, "value", "Metric", "intrinsic", "count")
        self.assertEqual([r["pipeline"] for r in compared], list(self.ns["PIPELINES"]))
        self.assertEqual((compared[0]["difference"], compared[0]["llama_count"], compared[0]["qwen_count"]), (.4, 2, 1))
        self.assertIsNone(compared[2]["difference"])
        seconds = self.ns["compare_model_metric"](rows, "value", "Time", "runtime", "count", "seconds")
        self.assertEqual(seconds[0]["unit"], "seconds")
        self.assertEqual(seconds[0]["difference"], .4)


if __name__ == "__main__":
    unittest.main()
