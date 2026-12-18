# Knowledge graph notebooks

Generate RDFs and compare **Llama** and **Qwen** across three pipelines:
`kg_a` (prompt), `kg_b` (ontology) and `kg_c` (hybrid).

| Notebook | Purpose |
| --- | --- |
| [`create.ipynb`](create.ipynb) | Generate RDFs and resume completed graphs. |
| [`task_evaluate.ipynb`](task_evaluate.ipynb) | Evaluate RDFs and compare models by metric and query type. |
| [`task_evaluate_qwen.ipynb`](task_evaluate_qwen.ipynb) | Evaluate only Qwen, with Portuguese charts and majority voting across pipelines. |

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook
```

Create `.venv` only on the first run; on later runs, activate it and start Jupyter.
Keep the same Python minor version when reusing an environment. Running `venv`
over an existing `.venv` preserves installed packages, including compiled extensions
that may fail to import with a different Python version. When changing Python
versions, create a fresh environment and reinstall `requirements.txt`.

Generation needs the construction APIs on ports **5000**, **5100** and **5050**.
Set `OLLAMA_MODEL` to match their model. Evaluation uses both model folders and
needs KGHeartBeat on port **5005**; it can run directly on the saved RDFs.

Inputs are `data/gold_verdict.csv` and `data/analyze/{llama,qwen}/kg_*_rdf.csv`.
Set `test = True` for `data/test_verdict.csv`. URLs and paths can be overridden
with environment variables or `.env`.

Evaluation writes `kg_*_query.csv` and `kg_*_evaluate.csv` beside each RDF CSV.
It compares RDF terms exactly and reports accuracy, precision, recall and F1 for entity,
predicate and ID queries. Missing RDFs contribute zero to extrinsic scores.
Intrinsic scores average five KGHeartBeat dimensions; unavailable values remain null.
Each notebook is self-contained, with one chart per output cell.

Run the notebook tests with `python -m unittest discover -s tests`.
