"""Copy trusted HippoRAG artifacts and materialize their FAISS caches outside the originals."""
import argparse
import pickle
import shutil
from pathlib import Path

import faiss
import numpy as np
import polars as pl


def prepare(source, root):
    dest = root/source.name
    dest.mkdir(parents=True, exist_ok=False)
    model = 'llm3_llm5'
    (dest/model).mkdir()
    for path in [Path('openie_results_ner_llm3.json'), Path(model)/'graph.pickle']:
        shutil.copyfile(source/path, dest/path)
    for name in ['chunk','entity','fact']:
        folder = Path(model)/f'{name}_embeddings'
        target = dest/folder
        target.mkdir()
        parquet = folder/f'vdb_{name}.parquet'
        shutil.copyfile(source/parquet, dest/parquet)
        build(dest/parquet, name)


def build(path, name):
    # Same row order and normalization as FaissEmbeddingStore._upsert.
    df = pl.read_parquet(path)
    ids = df['hash_id'].to_list()
    if not ids or len(ids)!=len(set(ids)) or df['embedding'].list.len().n_unique()!=1:
        raise ValueError(f'Invalid embeddings in {path}')
    vectors = df['embedding'].explode().to_numpy().reshape(len(ids),-1).astype('float32')
    if not np.isfinite(vectors).all():
        raise ValueError(f'Non-finite embeddings in {path}')
    index = faiss.IndexFlatIP(vectors.shape[1])
    faiss.normalize_L2(vectors)
    index.add(vectors)
    faiss.write_index(index, str(path.parent/f'faiss_{name}.index'))
    with (path.parent/f'id_mapping_{name}.pkl').open('xb') as f:
        pickle.dump(dict(texts=df['content'].to_list(),faiss_id_to_hash_id=dict(enumerate(ids)),
                         hash_id_to_faiss_id={h:i for i,h in enumerate(ids)}), f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('sources',type=Path,nargs='+')
    args = parser.parse_args()
    for source in args.sources:
        prepare(source,args.root)
