"""Fresh retrieval on private working copies. Linux fork shares read-only vectors."""
import gc
import json
import multiprocessing as mp
import os
from dataclasses import asdict

import numpy as np
from hipporag import HippoRAG
from hipporag.StandardRAG import StandardRAG
from hipporag.utils.config_utils import BaseConfig
from bioasq_eval import sha


def one(item):
    qid, query = item
    events.clear()
    result = engine.retrieve([query], num_to_retrieve=200)[0]
    return qid, result.docs, dict(events)


def observe(rag):
    rerank = rag.rerank_facts
    infer = rag.rerank_filter.llm_infer_fn

    def track(query, scores):
        if not len(scores):
            events['no_candidates'] = 1
        ids, facts, log = rerank(query, scores)
        if not facts:
            events['dense_fallback'] = 1
        if 'error' in log:
            events['rerank_error'] = 1
        return ids, facts, log

    def call(**kwargs):
        try:
            return infer(**kwargs)
        except Exception:
            events['llm_error'] = 1
            raise

    rag.rerank_facts = track
    rag.rerank_filter.llm_infer_fn = call


def retrieve(a, data, pending):
    global engine, events
    events = {}
    meta = json.loads(a.vectors.with_name('vectors.json').read_text())
    vectors = np.load(a.vectors)
    if meta['dataset'] != sha(a.dataset) or len(vectors) != len(data['queries']) or not np.isfinite(vectors).all():
        raise ValueError('Invalid query cache')
    os.environ.setdefault('OPENAI_API_KEY', 'unused')
    cfg = BaseConfig(dataset='bio', save_dir=str(a.source), llm_name='llm3',
                     llm_base_url='https://llm3-compute.cms.hu-berlin.de/v1',
                     embedding_model_name='llm5', embedding_batch_size=128,
                     embedding_base_url='https://llm5-compute.cms.hu-berlin.de/v1/')
    (a.out/'model.json').write_text(json.dumps(asdict(cfg),default=str,indent=2))
    cls = HippoRAG if a.system=='hippo' else StandardRAG
    engine = cls(global_config=cfg)
    engine.llm_model.cache_file_name = str(a.out/'llm3.sqlite')
    if set(engine.chunk_embedding_store.texts) != set(data['corpus'].values()):
        raise ValueError('Corpus mismatch')
    if a.system == 'hippo':
        expected = set(engine.chunk_embedding_store.hash_ids) | set(engine.entity_embedding_store.hash_ids)
        if len(expected)!=engine.graph.vcount() or expected!=set(engine.graph.vs['name']):
            raise ValueError('Graph mismatch')
        observe(engine)
    engine.prepare_retrieval_objects()
    if a.system == 'standard':
        # Match NumPy dot's promotion once instead of copying 1.8 GB per query.
        engine.passage_embeddings = engine.passage_embeddings.astype(
            np.result_type(engine.passage_embeddings, vectors), copy=False)
    # OpenAIEmbeddingModel.encode sends raw queries for both instructions.
    for table in engine.query_to_embedding.values():
        table.update(zip(data['queries'].values(), vectors))
    items = [(q,data['queries'][q]) for q in pending]
    if a.workers == 1:
        yield from map(one,items)
    else:
        gc.collect()
        gc.freeze()
        with mp.get_context('fork').Pool(a.workers) as pool:
            yield from pool.imap(one,items)
