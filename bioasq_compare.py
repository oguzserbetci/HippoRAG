"""Generate paired query deltas and a Markdown comparison from completed runs."""
import ast
import csv
import re
import sqlite3
import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

RUNS = {
    'saved_bioasq_subsample_corpus54254':'Saved ordinary',
    'saved_bioasq_subsample_pubtator_corpus54254':'Saved generic in PubTator folder',
    'saved_bioasq_subsample_pubtator_pubtator':'Saved explicit PubTator',
    'baseline':'StandardRAG',
    'before_bioasq_subsample':'Ordinary before',
    'before_bioasq_subsample_pubtator':'PubTator before',
    'after_bioasq_subsample':'Ordinary after',
    'after_bioasq_subsample_pubtator':'PubTator after',
}
KEYS = ['Recall@10','Recall@50','Recall@200','Precision@10','nDCG@10','nDCG@200','MRR@200']


def audit_cache(path):
    """Audit the reranker's output section without importing the inference stack."""
    counts = dict(replies=0, empty=0, malformed=0, truncated=0)
    cache = path/'llm3.sqlite'
    if not cache.is_file():
        return counts
    with sqlite3.connect(cache.resolve().as_uri()+'?mode=ro', uri=True) as db:
        for response, meta in db.execute('SELECT message, metadata FROM cache'):
            counts['replies'] += 1
            counts['truncated'] += json.loads(meta).get('finish_reason') == 'length'
            fields = re.split(r'(?m)^[ \t]*\[\[ ## (\w+) ## \]\].*$', response)
            try:
                payload = dict(zip(fields[1::2], fields[2::2]))['fact_after_filter'].strip()
                try:
                    value = json.loads(payload)
                except json.JSONDecodeError:
                    value = ast.literal_eval(payload)
                facts = value['fact']
                if not isinstance(facts, list) or not all(isinstance(t, list) and
                        all(isinstance(x, str) for x in t) for t in facts):
                    raise ValueError('Invalid fact list')
                counts['empty'] += not facts
            except (KeyError, ValueError, SyntaxError, TypeError):
                counts['malformed'] += 1
    return counts


def plot(root, runs):
    colors = ['#64748b','#0e7490','#4f46e5','#d97706','#c026d3','#15803d','#b91c1c']
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="490" viewBox="0 0 1000 490">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="15" fill="#172033">',
           '<text x="54" y="36" font-size="22" font-weight="bold">BioASQ · Recall at retrieval depth</text>']
    ks = (1,2,5,10,20,30,50,100,150,200)
    for i in range(6):
        y = 425-70*i
        svg.append(f'<path d="M66 {y}H690" stroke="#dce2eb"/><text x="18" y="{y+5}">{i*20}%</text>')
    for i,k in enumerate(ks):
        svg.append(f'<text x="{66+69*i}" y="451" text-anchor="middle">{k}</text>')
    names = [name for name in runs if not name.startswith("Saved generic")]
    for j,name in enumerate(names):
        rows = list(runs[name].values())
        pts = " ".join(f"{66+69*i},{425-350*mean(row[f'Recall@{k}'] for row in rows):.2f}" for i,k in enumerate(ks))
        y = 93+j*43
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{colors[j]}" stroke-width="2.5"/>')
        svg.append(f'<path d="M718 {y}h22" stroke="{colors[j]}" stroke-width="4"/><text x="750" y="{y+5}">{name}</text>')
    svg.append('</g></svg>')
    (root/'recall.svg').write_text(''.join(svg))


def compare(root):
    runs = {}
    audit = {}
    report = ['# BioASQ retrieval comparison','',
              'Each completed run covers 5,729 questions. Scores use distinct available passage texts. '
              'Of 61,278 relevance judgments, 3,891 refer to absent documents. '
              'All 81 questions without an available relevant passage receive zero.','',
              'The two generic saved files have identical top-200 rankings. Only the explicitly named '
              'PubTator file is treated as a separate historical result. Saved-run times measure rescoring only.','',
              '|Run|'+'|'.join(KEYS)+'|Seconds¹|Fallbacks|Errors|','|---|'+'---:|'*(len(KEYS)+3)]
    for name,label in RUNS.items():
        path = root/name
        if not (path/'summary.json').exists():
            continue
        s = json.loads((path/'summary.json').read_text())
        with (path/'rankings.jsonl').open() as f:
            runs[label] = {r['qid']:r['metrics'] for r in map(json.loads,f)}
        if len(runs[label]) != 5729:
            raise ValueError(f'Incomplete {label}')
        events = s['events']
        if name.startswith(('before_', 'after_')):
            audit[label] = audit_cache(path)
        errors = sum(events.get(k,0) for k in ('llm_error','rerank_error','no_candidates'))
        report.append('|'+label+'|'+''.join(f"{s['metrics'][k]:.5f}|" for k in KEYS)
                      +f"{s['last_session_seconds']:.1f}|"+('—|—|' if name.startswith('saved') else
                      f"{events.get('dense_fallback',0)}|{errors}|"))
    report += ['', '¹ Last session from evaluator startup, excluding query encoding, FAISS conversion and interpreter preloading. '
               'Errors count observed rerank exceptions, failed LLM calls and empty candidate lists.','',
               '## Paired changes','', 'Positive values favor the second system. The CSV includes all cutoffs.','',
               '|From|To|Δ Recall@10|Wins / ties / losses|Δ nDCG@10|Δ MRR@200|','|---|---|---:|---|---:|---:|']
    with (root/'paired.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        keys=list(next(iter(next(iter(runs.values())).values())))
        writer.writerow(['from','to','qid']+keys)
        for a,b in combinations(runs,2):
            if runs[a].keys()!=runs[b].keys():
                raise ValueError('Different query sets')
            diffs=[]
            for q,v in runs[a].items():
                row={k:runs[b][q][k]-v[k] for k in keys}
                writer.writerow([a,b,q,*row.values()])
                diffs.append(row)
            vals=[r['Recall@10'] for r in diffs]
            counts=[sum(x>0 for x in vals),vals.count(0),sum(x<0 for x in vals)]
            report.append(f'|{a}|{b}|{mean(vals):+.5f}|'+ ' / '.join(map(str,counts))+
                          f"|{mean(r['nDCG@10'] for r in diffs):+.5f}|{mean(r['MRR@200'] for r in diffs):+.5f}|")
    report += ['', '## Run status','']+[f"- {label} — {'complete' if label in runs else 'no completed result'}" for label in RUNS.values()]
    report += ['', '## Reranker responses','',
               'The table below counts unique cached replies. Malformed replies include missing or invalid fact sections. '
               'The reranker falls back to dense retrieval when parsing fails. These replies are separate from request errors above.','',
               '|Run|Replies|Valid empty fact lists|Malformed|Truncated|','|---|---:|---:|---:|---:|']
    for label, counts in audit.items():
        report.append('|'+label+'|'+ '|'.join(map(str,counts.values()))+'|')
    (root/'rerank_audit.json').write_text(json.dumps(audit,indent=2))
    plot(root, runs)
    report += ['', '![Recall at each cutoff](recall.svg)']
    (root/'comparison.md').write_text('\n'.join(report)+'\n')


if __name__=='__main__':
    compare(Path(sys.argv[1]))
