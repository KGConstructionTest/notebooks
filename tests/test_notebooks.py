"""Regression tests for the self-contained RDF generation notebook."""


import ast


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


if __name__ == "__main__":
    unittest.main()
