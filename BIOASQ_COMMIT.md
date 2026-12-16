# BioASQ commit manifest

Base revision `9a72fde24fdee31655307de2dc852b96a09a40dc`. Use the working versions of these files. The staged versions alone omit the fixes. No commit or index change is required to run the evaluation.

## Include from the existing checkout

| Path | Hunks relative to the base |
|---|---|
| `src/hipporag/HippoRAG.py` | All retrieval changes. Include FAISS and retrieval metric imports, store initialization, retrieval scoring, synonym search, preparation, query embedding arguments, fact and passage search, reranking and graph weighting. |
| `src/hipporag/faiss_embedding_store.py` | Entire new file including working-tree changes. It implements normalized inner-product retrieval, row mappings, persistence, reconstruction and empty searches. |
| `src/hipporag/evaluation/retrieval_eval.py` | The single hunk following RetrievalRecall adds the three metric classes imported by HippoRAG. The CLI scores all systems independently using one common routine. |

## Include new files in full

- `bioasq_eval.py`, `bioasq_run.py`, `bioasq_vectors.py`, `bioasq_prepare.py`, `bioasq_compare.py`
- `test_bioasq.py`, `requirements-bioasq.txt`, `bioasq_inputs.sha256`, `BIOASQ.md`, `BIOASQ_COMMIT.md`

## Keep separate

The base already routes llm aliases to OpenAIEmbeddingModel. Retain the base StandardRAG and embed_utils together, or separately pair the existing import removal in StandardRAG with deletion of embed_utils. Neither affects baseline scoring. Leave out changes to embedding_store (unused alternate search and indexing), OpenAI exception handling, SentenceTransformers registration and backend, offline OpenIE, templates, demos, unrelated package changes, notebooks, staging rules and deleted MuSiQue outputs. The dedicated requirements file is used with PYTHONPATH=src. No credentials, raw inputs, model caches, large output files, or local environment symlinks belong in Git.

## Exact patches

The run directory contains `pre-retrieval.patch` and `corrected-retrieval.patch`. Each applies independently to the base revision. The former preserves the original defects for the historical experiment. For a colleague who needs both revisions, share both patches plus the new files, or create two sequential commits in a separate clean checkout. Use the pre-fix patch first, run the before phase, then replace those three source files with the corrected versions and run the after phase. The run directory also contains `reproduction.patch` including all new files for a single corrected checkout. Apply it only on a clean copy of the base. Use `git apply --check` before applying any patch.
