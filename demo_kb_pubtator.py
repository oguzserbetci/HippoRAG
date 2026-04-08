import argparse
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
from typing import List

import numpy as np
import polars as pl
import srsly

from hipporag.utils.config_utils import BaseConfig
from hipporag.utils.llm_utils import TriplesModel
from hipporag.utils.misc_utils import QuerySolution
from src.hipporag import HippoRAG
from demo_local_bioasq import make_json_serializable, write_json


def main():
    save_dir = "outputs/bioasq_subsample_only_pubtator_wo_syn_rerun"  # Define save directory for HippoRAG objects (each LLM/Embedding model combination will create a new subdirectory)
    llm_model_name = "llm3"  # Any OpenAI model name
    llm_base_url = "https://llm3-compute.cms.hu-berlin.de/v1"
    embedding_model_name = "llm5"
    embedding_base_url = "https://llm5-compute.cms.hu-berlin.de/v1/"

    data = json.load(open("data/bioasq_subsample_202602.json"))
    corpus = data["corpus"]
    queries = data["queries"]
    answers = data["answers"]
    qrels = data["qrels"]

    # Dev sample
    # queries = dict(list(queries.items())[:10])
    # qrels = {k: v for k, v in qrels.items() if k in queries}
    # answers = {k: v for k, v in answers.items() if k in queries}
    # corpus = {k: v for k, v in corpus.items() if k in set([doc_id for qrel in qrels.values() for doc_id in qrel.keys()])}
    
    # breakpoint()
    
    print(f"Loaded {len(corpus)} documents, {len(queries)} queries, and {len(qrels)} qrels. Now starting HippoRAG...")

    config = BaseConfig(
        dataset="bio",
        max_new_tokens=4096,
        synonymy=False,
    )

    # Startup a HippoRAG instance
    hipporag = HippoRAG(
        global_config=config,
        save_dir=save_dir,
        llm_model_name=llm_model_name,
        llm_base_url=llm_base_url,
        embedding_model_name=embedding_model_name,
        embedding_base_url=embedding_base_url,
    )
    print("Corpus and queries loaded. Now loading KB and running RAG-QA...")

    df_concepts = pl.read_parquet("pubtator3_concepts.parquet")
    df_concepts = df_concepts.with_columns(
        pl.col("labels").list.eval(pl.element().str.replace_all(r'[^A-Za-z0-9 ]+', ' ').str.to_lowercase().str.strip_chars()).list.unique().list.drop_nulls().list.sort().list.join("|")
    )
    df_concepts = df_concepts.drop_nulls("labels")
    df_triples = pl.read_parquet("pubtator3_relations.parquet")
    df_triples = df_triples.filter(pl.col('pmid').is_in(list(corpus.keys())))
    df_concepts = df_concepts.filter(pl.col('pmid').is_in(list(corpus.keys())))

    print(
        f'Loaded {len(df_concepts)} concepts ({df_concepts["id"].n_unique()} unique) and {len(df_triples)} triples from PubTator3. Now preparing KB for HippoRAG...'
    )

    df_concepts = df_concepts.select(["pmid", "id", "labels"])
    triples = (
        df_triples.join(
            df_concepts,
            right_on=["id", "pmid"],
            left_on=["subject", "pmid"],
            how="left",
        )
        .join(
            df_concepts,
            right_on=["id", "pmid"],
            left_on=["object", "pmid"],
            how="left",
            suffix="_object",
        )
    )

    triples = triples.drop_nulls(["labels", "rel", "labels_object"])
    doc_ids = triples["pmid"].to_list()
    triples = triples.drop_nulls(["labels", "rel", "labels_object"]).select(["labels", "rel", "labels_object"])

    print(
        f"Loading KB with {len(df_concepts)} entities, {len(triples)} triples and {len(doc_ids)} documents..."
    )
    
    hipporag.load_kb(
        entities=df_concepts["labels"].unique().to_list(),
        triples=triples.rows(),
        doc_ids=doc_ids,
        corpus=corpus,
    )

    print(
        f"KB loaded. Starting RAG-QA with {len(queries)} queries, {len(corpus)} corpus documents, and {len(qrels)} qrels."
    )
    queries = list(queries.values())
    gold_docs = [[corpus[k] for k in qrels[qid].keys() if k in corpus] for qid in qrels]
    gold_answers = [a for a in answers.values()]

    name = config.dataset + f"_pubtator_corpus{len(corpus)}_queries{len(queries)}"
    if not Path(f"{save_dir}/{name}_retrieval_solutions.json").exists():
        query_solutions, overall_retrieval_result = hipporag.retrieve(
            queries=queries, gold_docs=gold_docs
        )
        write_json(
            f"{save_dir}/{name}_retrieval_solutions.json",
            make_json_serializable([asdict(s) for s in query_solutions]),
        )
        write_json(
            f"{save_dir}/{name}_overall_retrieval_result.json",
            make_json_serializable(overall_retrieval_result),
        )
    else:
        query_solutions = json.load(open(f"{save_dir}/{name}_retrieval_solutions.json"))
        query_solutions = [QuerySolution(**qs) for qs in query_solutions]
        overall_retrieval_result = json.load(
            open(f"{save_dir}/{name}_overall_retrieval_result.json")
        )

    # (
    #     query_solutions,
    #     all_response_message,
    #     all_metadata,
    #     overall_retrieval_result,
    #     overall_qa_results,
    # ) = hipporag.rag_qa(
    #     queries=query_solutions, gold_docs=gold_docs, gold_answers=gold_answers
    # )
    # write_json(
    #     f"{save_dir}/{name}_qa_solutions.json",
    #     make_json_serializable([asdict(s) for s in query_solutions]),
    # )
    # write_json(
    #     f"{save_dir}/{name}_qa_results.json", make_json_serializable(overall_qa_results)
    # )
    # write_json(
    #     f"{save_dir}/{name}_all_response_message.json",
    #     make_json_serializable(all_response_message),
    # )
    # write_json(
    #     f"{save_dir}/{name}_all_metadata.json", make_json_serializable(all_metadata)
    # )


if __name__ == "__main__":
    main()
