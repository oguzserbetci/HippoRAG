import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from bioasq_eval import metrics, saved
from hipporag import HippoRAG
from hipporag.faiss_embedding_store import FaissEmbeddingStore


class BioASQTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def store(self):
        return FaissEmbeddingStore(None, str(self.root), 4, 'fact')

    def test_metrics_and_alignment(self):
        self.assertEqual(metrics(set(), ['a'])['Recall@1'], 0)
        scores = metrics({'x','y'}, ['z','y','y'])
        self.assertEqual(scores['Recall@5'], .5)
        self.assertEqual(scores['Precision@2'], .5)
        self.assertEqual(scores['MRR@200'], .5)
        self.assertAlmostEqual(scores['nDCG@5'], 1/(1+np.log2(3)))
        path = self.root/'rows.json'
        path.write_text(json.dumps([dict(question='second', docs=['x']),dict(question='first',docs=['y'])]))
        self.assertEqual([q for q,_,_ in saved(path,{'a':'first','b':'second'})], ['b','a'])

    def test_cosine_reload_and_empty(self):
        db = self.store()
        empty = db.search(['x','y'], np.eye(2))
        self.assertEqual(set(empty), {'x','y'})
        self.assertEqual([len(a) for a in empty['x']], [0,0,0])
        x = np.array([[0,3],[-1,0],[4,1]],dtype='float32')
        db._upsert(['a','b','c'], ['A','B','C'], x)
        query = np.array([[3.,0.],[0.,2.]])
        exact = (query / np.linalg.norm(query,axis=1)[:,None]) @ (x / np.linalg.norm(x,axis=1)[:,None]).T
        for store in [db,self.store()]:
            result = store.search(['q','r'],query,k=10,query_batch_size=1)
            for i,key in enumerate(['q','r']):
                ids,positions,scores = result[key]
                order = np.argsort(-exact[i])
                np.testing.assert_array_equal(positions,order)
                np.testing.assert_array_equal(ids,np.array(list('abc'))[order])
                np.testing.assert_allclose(scores,exact[i,order],atol=1e-6)
            self.assertEqual(len(store.search(['q'], query[:1], k=0)['q'][0]),0)
        Path(db.id_mapping_filename).unlink()
        with self.assertRaises((ValueError,RuntimeError)):
            self.store()

    def test_delete_reload_and_reinsert(self):
        db = self.store()
        db._upsert(['a', 'b', 'c'], ['A', 'B', 'C'], [[1, 0], [1, 1], [0, 1]])
        with self.assertRaises(KeyError):
            db.delete(['a', 'missing'])
        self.assertEqual(db.faiss_index.ntotal, 3)
        db.delete(['b', 'b'])
        db = self.store()
        self.assertEqual(db.get_all_ids(), ['a', 'c'])
        self.assertEqual(db.get_row('c')['content'], 'C')
        ids, rows, scores = db.search(['q'], [[0, 1]])['q']
        self.assertEqual(ids.tolist(), ['c', 'a'])
        self.assertEqual(rows.tolist(), [1, 0])
        np.testing.assert_allclose(scores, [1, 0])
        db.delete({'a', 'c'})
        db = self.store()
        self.assertEqual(db.get_all_ids(), [])
        db._upsert(['b'], ['B'], [[1, 0]])
        self.assertEqual(self.store().hash_id_to_faiss_id, {'b': 0})

    def test_candidate_alignment(self):
        rag = HippoRAG.__new__(HippoRAG)
        rag.global_config = SimpleNamespace(linking_top_k=2)
        rag.fact_embedding_store = self.store()
        rag.fact_embedding_store._upsert(list('abc'), [str((k,'is','fact')) for k in 'abc'],
                                          [[0,1],[-1,0],[1,0]])
        rag.fact_node_keys = list('bac')
        rag.fact_key_to_idx = {k:i for i,k in enumerate(rag.fact_node_keys)}
        rag.query_to_embedding = {'triple':{'q':np.array([1.,0.])}}
        rag.rerank_filter = lambda q,facts,ids,**kw: (ids[::-1],facts[::-1],{})
        scores = rag.get_fact_scores('q')
        ids, facts, _ = rag.rerank_facts('q',scores)
        self.assertEqual([f[0] for f in facts], ['a','c'])
        self.assertEqual([rag.fact_node_keys[i] for i in ids], ['a','c'])
        np.testing.assert_allclose([scores[i] for i in ids],[.5,1.])

    def test_dense_fallback(self):
        rag = HippoRAG.__new__(HippoRAG)
        rag.ready_to_retrieve = True
        rag.all_retrieval_time = rag.rerank_time = rag.ppr_time = 0
        rag.get_query_embeddings = Mock()
        rag.query_to_embedding = {'passage':{'q':np.array([1.,0.])}}
        rag.get_fact_scores = Mock(return_value={})
        rag.rerank_facts = Mock(return_value=([],[],{}))
        rag.chunk_embedding_store = self.store()
        rag.chunk_embedding_store._upsert(['a','b'],['first','second'],[[0,1],[1,0]])
        rag.passage_node_keys = ['b','a']
        rag.passage_key_to_idx = {'b':0,'a':1}
        self.assertEqual(rag.retrieve(['q'],num_to_retrieve=1)[0].docs,['second'])

    def test_synonym_scores(self):
        rag = HippoRAG.__new__(HippoRAG)
        rag.global_config = SimpleNamespace(synonymy_edge_topk=3,synonymy_edge_query_batch_size=2,
                                            synonymy_edge_sim_threshold=.8)
        rag.entity_embedding_store = self.store()
        rag.entity_embedding_store._upsert(list('abc'),['alpha','beta','gamma'],[[1,0],[4,3],[0,1]])
        rag.node_to_node_stats = {}
        rag.add_synonymy_edges()
        self.assertAlmostEqual(rag.node_to_node_stats['a','b'],.8)
        self.assertNotIn(('a','c'),rag.node_to_node_stats)


if __name__ == '__main__':
    unittest.main()
