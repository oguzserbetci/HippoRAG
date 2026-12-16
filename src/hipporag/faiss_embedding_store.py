import numpy as np
from tqdm import trange
import os
from typing import Dict, List, Tuple
import logging
import faiss
import pickle
from .embedding_store import EmbeddingStore
import polars as pl

logger = logging.getLogger(__name__)

class FaissEmbeddingStore(EmbeddingStore):
    def __init__(self, embedding_model, db_filename, batch_size, namespace, embedding_dim=None):
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.namespace = namespace
        self.embedding_dim = embedding_dim

        if not os.path.exists(db_filename):
            logger.info(f"Creating working directory: {db_filename}")
            os.makedirs(db_filename, exist_ok=True)

        self.filename = os.path.join(db_filename, f"vdb_{self.namespace}.parquet")
        self.faiss_filename = os.path.join(db_filename, f"faiss_{self.namespace}.index")
        self.id_mapping_filename = os.path.join(db_filename, f"id_mapping_{self.namespace}.pkl")

        self.faiss_index = None
        self.faiss_id_to_hash_id = {}  # Maps FAISS internal IDs to hash_ids
        self.hash_id_to_faiss_id = {}  # Maps hash_ids to FAISS internal IDs

        self._load_data()

    def _load_data(self):
        have_mapping = os.path.exists(self.id_mapping_filename)
        have_index = os.path.exists(self.faiss_filename)
        if have_mapping != have_index:
            raise ValueError(f"Incomplete FAISS cache for {self.namespace}. Rebuild from a verified source.")
        if not have_mapping and os.path.exists(self.filename):
            df = pl.read_parquet(self.filename)
            hash_ids, texts, embeddings = df["hash_id"].to_list(), df["content"].to_list(), df["embedding"].explode().to_numpy().reshape(len(df), -1) if len(df) else []
            self.hash_ids, self.texts = [], []
            self.hash_id_to_idx, self.hash_id_to_row = {}, {}
            self.hash_id_to_text, self.text_to_hash_id = {}, {}
            if hash_ids:
                self._upsert(hash_ids, texts, embeddings)
        elif os.path.exists(self.id_mapping_filename):
            self.faiss_index = faiss.read_index(self.faiss_filename)
            self.embedding_dim = self.faiss_index.d

            with open(self.id_mapping_filename, 'rb') as f:
                mappings = pickle.load(f)
                self.faiss_id_to_hash_id = mappings.get('faiss_id_to_hash_id', {})
                self.hash_id_to_faiss_id = mappings.get('hash_id_to_faiss_id', {})
                self.texts = mappings.get('texts', [])
                n = self.faiss_index.ntotal
                if not (len(self.texts) == len(self.faiss_id_to_hash_id) == len(self.hash_id_to_faiss_id) == n):
                    raise ValueError("FAISS index and ID mapping sizes disagree")
                if any(self.hash_id_to_faiss_id.get(self.faiss_id_to_hash_id.get(i)) != i for i in range(n)):
                    raise ValueError("Inconsistent FAISS ID mapping")
                self.hash_ids = [self.faiss_id_to_hash_id[i] for i in range(n)]

            self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
            self.hash_id_to_row = {
                h: {"hash_id": h, "content": t}
                for h, t in zip(self.hash_ids, self.texts)
            }
            self.hash_id_to_text = {h: self.texts[idx] for idx, h in enumerate(self.hash_ids)}
            self.text_to_hash_id = {self.texts[idx]: h for idx, h in enumerate(self.hash_ids)}

            logger.info(f"Loaded {len(self.hash_id_to_faiss_id)} records from {self.faiss_filename} and {self.id_mapping_filename}")
        else:
            self.hash_ids, self.texts = [], []
            self.hash_id_to_idx, self.hash_id_to_row = {}, {}
            self.hash_id_to_text, self.text_to_hash_id = {}, {}

    def _initialize_faiss_index(self, embeddings=None):
        """Initialize FAISS index with existing embeddings"""
        if self.embedding_dim is None and embeddings is not None:
            self.embedding_dim = embeddings.shape[1]

        if self.embedding_dim is None:
            return  # Cannot initialize without knowing dimension

        # Create FAISS index (using IndexFlatIP for cosine similarity)
        self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)

        if embeddings is not None and len(embeddings) > 0:
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            self.faiss_index.add(embeddings)

            # Update ID mappings
            for i, hash_id in enumerate(self.hash_ids):
                self.faiss_id_to_hash_id[i] = hash_id
                self.hash_id_to_faiss_id[hash_id] = i

    def _save_data(self):
        # Save FAISS index
        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, self.faiss_filename)

        # Save ID mappings
        with open(self.id_mapping_filename, 'wb') as f:
            pickle.dump({
                'texts': self.texts,
                'faiss_id_to_hash_id': self.faiss_id_to_hash_id,
                'hash_id_to_faiss_id': self.hash_id_to_faiss_id
            }, f)

        # Update other mappings
        self.hash_id_to_row = {h: {"hash_id": h, "content": t} for h, t in zip(self.hash_ids, self.texts)}
        self.hash_id_to_idx = {h: idx for idx, h in enumerate(self.hash_ids)}
        self.hash_id_to_text = {h: self.texts[idx] for idx, h in enumerate(self.hash_ids)}
        self.text_to_hash_id = {self.texts[idx]: h for idx, h in enumerate(self.hash_ids)}
        logger.info(f"Saved {len(self.hash_ids)} records to {self.faiss_filename} and {self.id_mapping_filename}")

    def _upsert(self, hash_ids, texts, embeddings):
        if not (len(hash_ids) == len(texts) == len(embeddings)):
            raise ValueError("Mismatched IDs, texts and vectors")
        if not hash_ids:
            return
        if len(set(hash_ids)) != len(hash_ids) or any(h in self.hash_id_to_faiss_id for h in hash_ids):
            raise ValueError("Duplicate FAISS ID")
        # Update FAISS index
        if self.faiss_index is None:
            embedding_array = np.array(embeddings, dtype=np.float32)
            self.embedding_dim = embedding_array.shape[1]
            self.texts.extend(texts)
            self.hash_ids.extend(hash_ids)
            self._initialize_faiss_index(embedding_array)
        else:
            embedding_array = np.array(embeddings, dtype=np.float32)
            faiss.normalize_L2(embedding_array)

            start_id = self.faiss_index.ntotal
            self.faiss_index.add(embedding_array)
            self.hash_ids.extend(hash_ids)
            self.texts.extend(texts)

            # Update ID mappings
            for i, hash_id in enumerate(hash_ids):
                faiss_id = start_id + i
                self.faiss_id_to_hash_id[faiss_id] = hash_id
                self.hash_id_to_faiss_id[hash_id] = faiss_id

        logger.info(f"Saving new records.")
        self._save_data()

    def delete(self, hash_ids):
        """Remove vectors and reindex the remaining rows in IndexFlatIP order."""
        rows = {self.hash_id_to_faiss_id[key] for key in hash_ids}
        if not rows:
            return
        removed = self.faiss_index.remove_ids(np.array(sorted(rows), dtype=np.int64))
        if removed != len(rows):
            raise RuntimeError("FAISS removed an unexpected number of rows")
        self.hash_ids = [key for i, key in enumerate(self.hash_ids) if i not in rows]
        self.texts = [text for i, text in enumerate(self.texts) if i not in rows]
        self.faiss_id_to_hash_id = dict(enumerate(self.hash_ids))
        self.hash_id_to_faiss_id = {key: i for i, key in enumerate(self.hash_ids)}
        self._save_data()

    def search_self(self, k: int = 5) -> Dict[str, Tuple[List[str], List[float]]]:
        """
        For each embedding in the database, find its top-k most similar embeddings (excluding itself).

        Returns:
            Dict mapping hash_id to (list of top-k hash_ids, list of scores)
        """
        if self.faiss_index is None or self.faiss_index.ntotal == 0:
            return {}

        # Get all embeddings from the index in chunks to avoid memory issues
        results = {}

        for idx in trange(self.faiss_index.ntotal, desc='Searching self'):
            query_embedding = np.zeros((1, self.embedding_dim), dtype=np.float32)
            self.faiss_index.reconstruct(idx, query_embedding[0])
            scores, indices = self.faiss_index.search(query_embedding, min(k + 1, self.faiss_index.ntotal))
            topk_ids = []
            topk_scores = []
            for score, neighbor_idx in zip(scores[0], indices[0]):
                if neighbor_idx == idx:
                    continue  # skip self
                if neighbor_idx != -1 and neighbor_idx in self.faiss_id_to_hash_id:
                    hash_id = self.faiss_id_to_hash_id[neighbor_idx]
                    topk_ids.append(hash_id)
                    topk_scores.append(float(score))
                if len(topk_ids) == k:
                    break
            query_hash_id = self.faiss_id_to_hash_id[idx]
            results[query_hash_id] = (topk_ids, topk_scores)
        return results

    def get_embeddings(self, hash_ids, dtype=np.float32):
        """Reconstruct normalized rows in caller order, including repeated IDs."""
        if not len(hash_ids):
            return np.empty((0, self.embedding_dim or 0), dtype=dtype)
        rows = np.array([self.hash_id_to_faiss_id[h] for h in hash_ids], dtype=np.int64)
        return self.faiss_index.reconstruct_batch(rows).astype(dtype, copy=False)

    def get_embedding(self, hash_id, dtype=np.float32):
        return self.get_embeddings([hash_id], dtype=dtype)[0]

    def search(self, query_ids=None, query_embeddings=None, k=5, query_batch_size=1000):
        """Return (hash IDs, FAISS row numbers, cosine scores) per query, best first."""
        if (query_ids is None) != (query_embeddings is None):
            raise ValueError("Pass both query IDs and embeddings, or neither")
        if k < 0 or query_batch_size <= 0:
            raise ValueError("Invalid search depth or batch size")
        if query_ids is None:
            query_ids = self.hash_ids
        else:
            query_embeddings = np.asarray(query_embeddings)
            if query_embeddings.ndim != 2 or len(query_embeddings) != len(query_ids):
                raise ValueError("Expected one vector per query ID")
            if len(set(query_ids)) != len(query_ids):
                raise ValueError("Duplicate query IDs")
        depth = min(k, len(self.hash_ids))
        if not depth:
            return {q: (np.empty(0, str), np.empty(0, np.int64), np.empty(0, float))
                    for q in query_ids}
        results = {}
        for start in range(0, len(query_ids), query_batch_size):
            keys = query_ids[start:start + query_batch_size]
            if query_embeddings is None:
                vectors = self.faiss_index.reconstruct_n(start, len(keys))
            else:
                vectors = np.array(query_embeddings[start:start + len(keys)], dtype=np.float32,
                                   order="C", copy=True)
                if vectors.shape[1] != self.embedding_dim or not np.isfinite(vectors).all():
                    raise ValueError("Invalid search vectors")
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                vectors /= np.where(norms == 0, 1, norms)
            scores, rows = self.faiss_index.search(vectors, depth)
            for key, distances, positions in zip(keys, scores, rows):
                valid = positions >= 0
                positions = positions[valid]
                ids = np.asarray([self.faiss_id_to_hash_id[i] for i in positions], dtype=str)
                results[key] = (ids, positions, distances[valid].astype(float))
        return results
