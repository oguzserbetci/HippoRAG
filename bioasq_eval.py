"""Retrieval-only evaluation on a BioASQ JSON snapshot."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from collections import Counter

KS = (1, 2, 5, 10, 20, 30, 50, 100, 150, 200)


def metrics(gold, docs):
    seen = set()
    hits = 0
    dcg = ideal = rr = 0.
    result = {}
    for i in range(1, 201):
        weight = 1 / math.log2(i + 1)
        if i <= len(gold):
            ideal += weight
        if i <= len(docs):
            doc = docs[i-1]
            if doc in gold and doc not in seen:
                hits += 1
                dcg += weight
                rr = rr or 1/i
            seen.add(doc)
        if i in KS:
            result[f'Recall@{i}'] = hits / max(1, len(gold))
            result[f'Precision@{i}'] = hits / max(1, min(i, len(docs)))
            result[f'nDCG@{i}'] = dcg / (ideal or 1)
    result['MRR@200'] = rr
    return result


def saved(path, queries):
    # The original JSON arrays have one indented object per query.
    reverse = {q: k for k, q in queries.items()}
    if len(reverse) != len(queries):
        raise ValueError('Ambiguous question text')
    with path.open() as f:
        buf = ''
        decoder = json.JSONDecoder()
        while True:
            block = f.read(2**20)
            buf += block
            while True:
                buf = buf.lstrip(' \t\r\n[,')
                if not buf or buf.startswith(']'):
                    break
                try:
                    row, end = decoder.raw_decode(buf)
                except json.JSONDecodeError:
                    if not block:
                        raise
                    break
                buf = buf[end:]
                yield reverse[row['question']], row['docs'], {}
            if not block:
                if buf.strip() != ']':
                    raise ValueError('Incomplete JSON array')
                return


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def evaluate(a):
    start = time.monotonic()
    data = json.loads(a.dataset.read_text())
    queries, corpus, qrels = (data[k] for k in ('queries','corpus','qrels'))
    if set(queries) != set(qrels):
        raise ValueError('Query IDs do not match qrels')
    ids = {v:k for k,v in corpus.items()}
    gold = {q:{ids[corpus[d]] for d in rel if d in corpus} for q,rel in qrels.items()}
    selected = list(queries)[:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(a), dataset_sha=sha(a.dataset), evaluator=sha(Path(__file__)))
    files = [a.source] if a.system=='saved' else [a.vectors, *sorted((a.source/'llm3_llm5').glob('*/*.parquet'))]
    if a.system == 'hippo':
        files += [a.source/'llm3_llm5/graph.pickle', a.source/'openie_results_ner_llm3.json']
    config['inputs'] = {str(f):[f.stat().st_size,f.stat().st_mtime_ns] for f in files}
    if a.system != 'saved':
        config['code'] = {str(f):sha(f) for f in Path('src/hipporag').rglob('*.py')}
        config['runner'] = sha(Path('bioasq_run.py'))
    spec = json.dumps(config, default=str, sort_keys=True, indent=2)
    manifest = a.out/'config.json'
    if manifest.exists() and manifest.read_text()!=spec:
        raise ValueError('Configuration changed, use a new directory')
    if not manifest.exists():
        manifest.write_text(spec)
    summary = a.out/'summary.json'
    if summary.exists():
        print(summary.read_text())
        return
    path = a.out/'rankings.jsonl'
    done = set()
    totals = Counter()
    counts = Counter()
    def account(row):
        q = row['qid']
        if q in done or q not in gold:
            raise ValueError(q)
        done.add(q)
        totals.update(row['metrics'])
        counts.update(row['events'])
    if path.exists():
        with path.open('rb+') as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line.endswith(b'\n'):
                    f.truncate(pos)
                    break
                account(json.loads(line))
    pending = dict.fromkeys(q for q in selected if q not in done)
    if a.system=='saved':
        rows = saved(a.source,queries)
    else:
        from bioasq_run import retrieve
        rows = retrieve(a,data,pending)
    with path.open('a') as f:
        for q,docs,events in rows:
            if q not in pending:
                continue
            del pending[q]
            ranking = [ids[t] for t in docs[:200]]
            if len(ranking)!=200:
                events['short']=1
            if len(set(ranking))!=len(ranking):
                events['duplicate']=1
            row = dict(qid=q,docs=ranking,events=events,metrics=metrics(gold[q],ranking))
            account(row)
            print(json.dumps(row),file=f,flush=True)
            if not pending:
                break
    if pending or done!=set(selected):
        raise ValueError(f'Missing {len(pending)} queries')
    result = dict(queries=len(done), distinct_texts=len(ids), corpus=len(corpus),
                  missing_qrels=sum(len(set(qrels[q])-corpus.keys()) for q in selected),
                  total_qrels=sum(len(qrels[q]) for q in selected),
                  no_gold=sum(not gold[q] for q in selected),events=counts,
                  last_session_seconds=time.monotonic()-start,
                  metrics={k:v/len(done) for k,v in totals.items()})
    summary.write_text(json.dumps(result,indent=2))
    print(summary.read_text())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=Path('data/bioasq_subsample_202602.json'))
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--system',choices=['saved','hippo','standard'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--vectors',type=Path)
    p.add_argument('--limit',type=int)
    p.add_argument('--workers',type=int,default=4)
    evaluate(p.parse_args())
