# Reproduce BioASQ retrieval

Use the `bio` branch at merge `926dff3` or later. Commit `fed8509` contains the standalone evaluation changes. Run from the repository root on Linux with Python 3.10. Use only trusted graph and mapping files because they contain pickle data. Allow at least 50 GB of free storage for private working copies and substantial RAM for FAISS and igraph. This protocol evaluates retrieval only.

## Environment and inputs

Use a fresh virtual environment. The pinned direct dependencies reflect the working environment. The repository imports GPU and offline inference packages even for remote inference.

```bash
python -m pip install -r requirements-bioasq.txt
export PYTHONPATH=src PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 LITELLM_LOCAL_MODEL_COST_MAP=True
D=outputs/bioasq_reproduction
mkdir -p "$D"
# Use a writable local temporary directory for multiprocessing sockets.
export TMPDIR="${TMPDIR:-/tmp}"
sha256sum -c bioasq_inputs.sha256
sources=(outputs/bioasq_subsample outputs/bioasq_subsample_pubtator)
python bioasq_prepare.py "$D/work" "${sources[@]}"
python bioasq_vectors.py data/bioasq_subsample_202602.json "$D" "${sources[@]}"
```

Obtain the exact files listed in `bioasq_inputs.sha256` separately. The three solution files are needed only for historical scoring. Never point fresh evaluation at the original indices. Preparation creates new directories, converts the original parquet embeddings to unit-normalized float32 IndexFlatIP in original row order, and leaves original files untouched. Do this once.

The hosts in the runner must be reachable. The llm5 endpoint advertised `alexliap/Qwen3-Embedding-8B-FP8-DYNAMIC`. The llm3 endpoint exposed only an alias. No secret is needed on the original network. Use the same query cache for every system. For exact query replay copy `queries.npy` and `vectors.json` together from the run directory instead of calling the vector script. It checks the complete text set and probes twelve passages per source for cosine similarity above 0.98. Agreement is approximate. Historical serving versions are unknown. The existing OpenAI embedding adapter replaces newlines with spaces and sends no instruction prefix for either query task. A single query matrix therefore serves both. New llm3 generations may vary.

## Score saved rankings

```bash
for f in outputs/bioasq_subsample{,_pubtator}/*5729_queries_solutions.json; do
  n="$(basename "$(dirname "$f")")_$(basename "$f" | cut -d_ -f2)"
  python bioasq_eval.py --system saved --source "$f" --out "$D/smoke_$n" --limit 5
  python bioasq_eval.py --system saved --source "$f" --out "$D/saved_$n"
done
```

## Fresh runs

The current repository version runs the corrected experiment. To reproduce the earlier bugs, follow the [historical run instructions](BIOASQ_COMMIT.md) in a separate checkout. The same driver works with either version. Load the package before the CLI to avoid stalls during optional backend imports on the shared host.

```bash
run_eval() {
  python -u -c 'import hipporag,runpy;runpy.run_path("bioasq_eval.py",run_name="__main__")' "$@" --vectors "$D/queries.npy"
}
run_eval --system standard --source "$D/work/bioasq_subsample" --out "$D/baseline_smoke" --workers 1 --limit 5
run_eval --system standard --source "$D/work/bioasq_subsample" --out "$D/baseline" --workers 4
phase=after
for name in bioasq_subsample bioasq_subsample_pubtator; do
  run_eval --system hippo --source "$D/work/$name" --out "$D/${phase}_${name}_smoke" --workers 2 --limit 5
  run_eval --system hippo --source "$D/work/$name" --out "$D/${phase}_$name" --workers 10
done
python bioasq_compare.py "$D"
python -m unittest test_bioasq
```

Each run has a configuration, query-ID keyed JSONL rankings with metrics and events, and a summary on completion. Reissue an interrupted command with the same configuration to resume. Keep a separate output directory for each experiment. Use the same trusted artifacts on resume. Check the checksums separately. A run's private SQLite cache permits reuse of its own completed requests. The driver preloads StandardRAG's passage matrix at NumPy's dot-product result precision to avoid repeated promotion.

All 5,729 unique question texts map to query IDs. Relevance is restricted to corpus IDs and then deduplicated by text. Eight of the 54,254 document IDs duplicate another passage. Rankings store the last corpus ID for each distinct text. Duplicated retrieved texts consume rank but earn credit only once. Empty gold sets receive zero. Precision divides by returned depth up to k. nDCG uses binary gains and log base two discounts. MRR stops at 200. See `comparison.md`, `recall.svg`, and `paired.csv`. The report is specific to this snapshot.
