"""Cache llm5 queries with the same text preprocessing as OpenAIEmbeddingModel."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from openai import OpenAI
import polars as pl

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def encode(client, texts):
    data = client.embeddings.create(model='llm5', input=[t.replace('\n',' ') or ' ' for t in texts]).data
    assert [v.index for v in data] == list(range(len(texts)))
    x = np.asarray([v.embedding for v in data])
    return x / np.linalg.norm(x, axis=1, keepdims=True)

if __name__ == '__main__':
    dataset, out, *sources = sys.argv[1:]
    out = Path(out)
    client = OpenAI(base_url='https://llm5-compute.cms.hu-berlin.de/v1/', api_key='unused', timeout=60)
    data = json.loads(Path(dataset).read_text())
    queries = list(data['queries'].values())
    meta = dict(dataset=digest(dataset), model=client.models.list().data[0].model_dump(), checks={})
    for source in sources:
        df = pl.read_parquet(Path(source)/'llm3_llm5/chunk_embeddings/vdb_chunk.parquet')
        assert set(df['content']) == set(data['corpus'].values())
        sample = df[::max(1,len(df)//12)][:12]
        ref = np.stack(sample['embedding'].to_list())
        x = encode(client, sample['content'].to_list())
        cos = (x*ref).sum(1)/np.linalg.norm(ref,axis=1)
        meta['checks'][source] = [len(df),ref.shape[1],cos.tolist()]
        print(source,meta['checks'][source],flush=True)
        (out/'vectors.json').write_text(json.dumps(meta,indent=2))
        if min(cos)<0.98:
            raise ValueError('Passage embeddings incompatible')
    vectors=[]
    for i in range(0,len(queries),128):
        vectors.append(encode(client,queries[i:i+128]))
        print(i, flush=True)
    np.save(out/'queries.npy',np.vstack(vectors))
