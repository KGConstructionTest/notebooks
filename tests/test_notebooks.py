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
                self.assertEqual(int(metrics[key]["planned_queries"]), 12)
                self.assertEqual(int(metrics[key]["evaluated_queries"]), 6)
                self.assertEqual(int(metrics[key]["skipped_queries"]), 6)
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


class QwenEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main = evaluation_namespace()
        cls.ns = definitions("task_evaluate_qwen.ipynb")

    def test_qwen_only_configuration_and_single_chart_cells(self):
        check_layout(self, "task_evaluate_qwen.ipynb")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"ANALYZE_CSV_DIR": str(root), "GOLD_VERDICT_CSV": str(root / "gold.csv"),
                   "TEST_VERDICT_CSV": str(root / "gold.csv"),
                   "LLAMA_KG_A_RDF_CSV": str(root / "must-not-be-used.csv")}
            config = {}
            notebook = nbformat.read(ROOT / "task_evaluate_qwen.ipynb", as_version=4)
            with patch.dict(os.environ, env, clear=True), patch("dotenv.load_dotenv"), contextlib.redirect_stdout(io.StringIO()):
                for index, cell in enumerate(notebook.cells):
                    if cell.cell_type == "code":
                        exec(compile(cell.source, f"task_evaluate_qwen.ipynb:cell{index}", "exec"), config)
                    if "normalize_graph_key" in config:
                        break
            self.assertEqual(tuple(config["MODEL_FAMILIES"]), ("qwen",))
            jobs = {f"qwen/{pipeline}" for pipeline in self.ns["PIPELINES"]}
            for name, suffix in (("RDF_SOURCES", "rdf"), ("QUERY_OUTPUTS", "query"), ("EVALUATION_OUTPUTS", "evaluate")):
                self.assertEqual(set(config[name]), jobs)
                for key, path in config[name].items():
                    self.assertEqual(path, root / "qwen" / f"{key.split('/')[1]}_{suffix}.csv")
            outputs = [*config["QUERY_OUTPUTS"].values(), *config["EVALUATION_OUTPUTS"].values()]
            self.assertEqual(len(set(outputs)), 6)
        chart_cells = []
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            tree = ast.parse(cell.source)
            functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
            self.assertLessEqual(len(functions), 1)
            if functions:
                continue
            plots = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id.startswith("plot_")]
            if plots:
                self.assertEqual(len(plots), 1)
                self.assertEqual(len(tree.body), 1)
                self.assertIsInstance(tree.body[0], ast.Expr)
                chart_cells.append(cell)
        self.assertTrue(chart_cells)

    def test_qwen_exports_and_full_graph_identifier_match_the_main_notebook(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            golden = synthetic_gold()
            gold, source = root / "gold.csv", root / "rdf.csv"
            write_csv(gold, golden)
            rdf = golden[0]["rdf"].replace('"Target 1"@en', '"Different target"@en')
            write_csv(source, [{"identifier": "Synthetic_alpha", "rdf": rdf, "creation_duration_seconds": "3"}])
            protected = {path: path.read_bytes() for path in (gold, source)}
            payload = {"score": 70., "normalized_score": .7,
                       "dimension_scores": {field: .3 for field in self.ns["HEARTBEAT_DIMENSIONS"]}}
            results = []
            with patch("requests.post", return_value=Response(payload)) as post:
                for name, namespace in (("main", self.main), ("qwen", self.ns)):
                    metrics, query = root / f"{name}_evaluate.csv", root / f"{name}_query.csv"
                    questions = namespace["load_reference_questions"](gold, "same-gold")
                    _, details = namespace["evaluate_pipeline"]("qwen/kg_a", source, metrics, questions,
                                                                "http://heartbeat.invalid", 1, query_output_path=query)
                    analysis = namespace["prepare_results_analysis"](
                        {"kg_a": details}, {"kg_a": csv_rows(metrics)[0]}, questions)
                    self.assertEqual(analysis["full"][0]["rows"], 12)
                    self.assertEqual(analysis["full"][0]["executed"], 6)
                    exported = [{key: value for key, value in row.items() if key != "query_duration_seconds"}
                                for row in csv_rows(query)]
                    scores = {key: value for key, value in csv_rows(metrics)[0].items() if "query_duration_" not in key}
                    results.append((exported, scores))
                self.assertEqual(post.call_count, 2)
            self.assertEqual(results[0], results[1])
            self.assertEqual(int(results[1][1]["planned_queries"]), 12)
            self.assertEqual(int(results[1][1]["evaluated_queries"]), 6)
            self.assertEqual(int(results[1][1]["skipped_queries"]), 6)
            self.assertAlmostEqual(float(results[1][1]["macro_f1"]), 5 / 12)
            for path, before in protected.items():
                self.assertEqual(path.read_bytes(), before)
            for namespace in (self.main, self.ns):
                question = namespace["question_from_row"](golden[2], "synthetic")
                central = json.loads(golden[2]["result"])[0]
                for turtle, expected in ((f'{central} <urn:description> "Only a literal property" .', [central]),
                                         ('<urn:local> <urn:identifier> "Q2" .', [])):
                    graph = namespace["Graph"]().parse(data=turtle, format="turtle")
                    self.assertEqual(json.loads(namespace["execute_query"](graph, question)["actual_answer"]), expected)

    def test_vote_criteria_use_one_macro_f1_per_type_plus_dimensions_and_time(self):
        methods = tuple(self.ns["PIPELINES"])
        fields = ("accuracy", "precision", "recall", "macro_f1")
        expected, by_type, intrinsic = {}, [], []
        for kind_number, kind in enumerate(("entity", "predicate", "id")):
            for method_number, method in enumerate(methods):
                row = {"kg": method, "query_type": kind}
                for metric_number, field in enumerate(fields):
                    value = (kind_number * 12 + metric_number * 3 + method_number) / 40
                    row[field] = value
                    if field == "macro_f1":
                        expected.setdefault((kind, field), {})[method] = value
                by_type.append(row)
        for method_number, method in enumerate(methods):
            row = {"kg": method, "kgheartbeat_normalized_score": 99. - method_number}
            for dimension_number, dimension in enumerate(self.ns["HEARTBEAT_DIMENSIONS"]):
                field = "kgheartbeat_dimension_" + dimension
                value = None if method == "kg_b" and dimension == "consistency" else (dimension_number + method_number) / 10
                row[field] = value
                expected.setdefault(("intrinsic", field), {})[method] = value
            intrinsic.append(row)
        durations = {"kg_a": 300., "kg_b": 301., "kg_c": 1200.}
        expected["runtime", "creation_mean"] = durations
        analysis = {"names": list(methods), "by_type": by_type, "intrinsic": intrinsic,
                    "full": [{"kg": method, "rows": 12,
                              **{field: 999. for field in fields}} for method in methods],
                    "runtime": [{"kg": method, "creation_mean": durations[method]} for method in methods]}
        criteria = self.ns["build_vote_criteria"](analysis)
        self.assertEqual(len(criteria), 9)
        self.assertEqual(Counter(row["category"] for row in criteria),
                         {"entity": 1, "predicate": 1, "id": 1, "intrinsic": 5, "runtime": 1})
        self.assertEqual({(row["category"], row["metric"]) for row in criteria}, set(expected))
        query_criteria = [row for row in criteria if row["category"] in ("entity", "predicate", "id")]
        self.assertEqual({row["metric"] for row in query_criteria}, {"macro_f1"})
        for row in criteria:
            self.assertEqual(row["values"], expected[row["category"], row["metric"]])
            self.assertTrue(row["label"])
            runtime = row["category"] == "runtime"
            self.assertEqual(row["direction"], "min" if runtime else "max")
            self.assertEqual(row["unit"], "seconds" if runtime else "score")

    def test_lower_mean_creation_time_wins_and_equal_intrinsic_scores_tie(self):
        timing = {"category": "runtime", "metric": "creation_mean", "label": "Mean creation",
                  "values": {"kg_a": 300., "kg_b": 301., "kg_c": 1200.},
                  "direction": "min", "unit": "seconds"}
        intrinsic = {"category": "intrinsic", "metric": "kgheartbeat_dimension_accuracy", "label": "Structural accuracy",
                     "values": {"kg_a": 1., "kg_b": 1., "kg_c": 1.},
                     "direction": "max", "unit": "score"}
        result = self.ns["majority_vote"]([timing, intrinsic])
        self.assertEqual(result["votes"], {"kg_a": 1, "kg_b": 0, "kg_c": 0})
        self.assertEqual((result["valid_votes"], len(result["ties"]), len(result["unavailable"])), (1, 1, 0))
        self.assertEqual(result["leader"], "kg_a")
        self.assertTrue(result["has_majority"])
        self.assertEqual(result["ties"][0]["category"], "intrinsic")
        unrounded = {**timing, "values": {"kg_a": 300.000001, "kg_b": 300., "kg_c": 1200.}}
        self.assertEqual(self.ns["criterion_vote"](unrounded)["winner"], "kg_b")
        for values in (timing["values"], {"kg_a": None, "kg_b": None, "kg_c": None}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.ns["criterion_vote"]({**timing, "direction": "unknown", "values": values})

    def test_majority_vote_distinguishes_plurality_ties_and_unavailable_metrics(self):
        def criterion(values):
            return {"category": "synthetic", "metric": "score", "label": "Crit\u00e9rio", "values": values}

        def vote_for(method):
            return criterion({key: float(key == method) for key in self.ns["PIPELINES"]})

        criteria = [vote_for("kg_a"), vote_for("kg_a"), vote_for("kg_b"), vote_for("kg_c")]
        plurality = self.ns["majority_vote"](criteria)
        self.assertEqual(plurality["votes"], {"kg_a": 2, "kg_b": 1, "kg_c": 1})
        self.assertEqual((plurality["leader"], plurality["valid_votes"], plurality["share"]), ("kg_a", 4, .5))
        self.assertFalse(plurality["has_majority"])
        majority = self.ns["majority_vote"](criteria + [vote_for("kg_a")])
        self.assertTrue(majority["has_majority"])
        self.assertEqual((majority["leader"], majority["share"]), ("kg_a", .6))
        tied_ranking = self.ns["majority_vote"]([vote_for("kg_a"), vote_for("kg_b")])
        self.assertIsNone(tied_ranking["leader"])
        self.assertFalse(tied_ranking["has_majority"])
        near_tie = criterion({"kg_a": 1., "kg_b": 1. + 5e-13, "kg_c": .2})
        clear_vote = criterion({"kg_a": 1., "kg_b": 1. + 2e-12, "kg_c": .2})
        invalid = [criterion({"kg_a": value, "kg_b": .8, "kg_c": .9})
                   for value in (None, float("nan"), float("inf"))]
        result = self.ns["majority_vote"]([near_tie, clear_vote, *invalid])
        self.assertEqual(result["votes"], {"kg_a": 0, "kg_b": 1, "kg_c": 0})
        self.assertEqual((result["valid_votes"], len(result["ties"]), len(result["unavailable"])), (1, 1, 3))
        self.assertEqual(Counter(row["status"] for row in result["decisions"]),
                         {"voto": 1, "empate": 1, "indispon\u00edvel": 3})
        no_votes = self.ns["majority_vote"]([near_tie, *invalid])
        self.assertEqual(no_votes["votes"], {"kg_a": 0, "kg_b": 0, "kg_c": 0})
        self.assertEqual((no_votes["valid_votes"], no_votes["share"]), (0, 0.))
        self.assertIsNone(no_votes["leader"])
        self.assertFalse(no_votes["has_majority"])


if __name__ == "__main__":
    unittest.main()
