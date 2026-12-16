# BioASQ commit manifest

Commit `fed8509` contains the standalone BioASQ changes against `9a72fde24fdee31655307de2dc852b96a09a40dc`. Merge `926dff3` integrates them with the vector database changes on `bio` and removes the obsolete StandardRAG import. To run the corrected evaluation, follow [BIOASQ.md](BIOASQ.md) directly.

## Retrieval changes in fed8509

| Path | Hunks relative to the base |
|---|---|
| `src/hipporag/HippoRAG.py` | All retrieval changes. Include FAISS and retrieval metric imports, store initialization, retrieval scoring, synonym search, preparation, query embedding arguments, fact and passage search, reranking and graph weighting. |
| `src/hipporag/faiss_embedding_store.py` | New FAISS store. It implements normalized inner-product retrieval, row mappings, persistence, reconstruction and empty searches. |
| `src/hipporag/evaluation/retrieval_eval.py` | The single hunk following RetrievalRecall adds the three metric classes imported by HippoRAG. The CLI scores all systems independently using one common routine. |

## Evaluation files in fed8509

- `bioasq_eval.py`, `bioasq_run.py`, `bioasq_vectors.py`, `bioasq_prepare.py`, `bioasq_compare.py`
- `test_bioasq.py`, `requirements-bioasq.txt`, `bioasq_inputs.sha256`, `BIOASQ.md`, `BIOASQ_COMMIT.md`

## Historical run instructions

The original pre-fix evaluation used uncommitted changes. Its exact source is preserved in `pre-retrieval.patch` in the original evaluation output directory. Obtain that file separately along with the inputs listed in `bioasq_inputs.sha256`. The current branch already contains the corrected code.

For a historical comparison, start in a separate clean checkout at `9a72fde`. Restore the ten evaluation files listed above from `fed8509`, then use `git apply --check` and `git apply` with the pre-fix patch. Run the fresh commands in [BIOASQ.md](BIOASQ.md) with `phase=before`. Run the corrected phase from the current branch using the same absolute output directory and query vectors. Keep the two sets of rankings in their separate phase directories. Compare them with `python bioasq_compare.py "$D"`.
