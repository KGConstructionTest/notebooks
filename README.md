# RDF generation

[`create.ipynb`](create.ipynb) generates and resumes RDFs with three pipelines:
`kg_a` (prompt), `kg_b` (ontology) and `kg_c` (hybrid).

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook
```

Start the construction APIs on ports **5000**, **5100** and **5050**.
Set `OLLAMA_MODEL` to the model used by those APIs. Llama and Qwen outputs use
separate folders; changing this setting does not change the model running in the APIs.

- Input: `data/gold_verdict.csv`; `test = True` selects `data/test_verdict.csv`.
- Output: `data/analyze/{llama,qwen}/kg_{a,b,c}_rdf.csv`.
- Existing graph identifiers are skipped when resuming.
- Environment variables or `.env` can override URLs and paths.

Run the notebook tests with `python -m unittest discover -s tests`.
