# Papers, read in full text on arXiv (tables and methods sections)

| paper | what it reports | what it means here |
|---|---|---|
| [FinAgent-RAG, 2605.05409](https://arxiv.org/abs/2605.05409) | bge-base fine-tuned on FinQA with 26,879 near-miss passages (4.3 per question): Recall@5 on FinQA 72.6 to 82.3. Without line-item swaps 77.6, without other-year passages 79.2. Searches the whole collection. 2 hours on an A100. | The most promising idea to train. Its ConvFinQA collection is the FinQA one, so training on FinQA would leak into ConvFinQA unless shared filings are removed. |
| [BM25 to Corrective RAG, 2604.01733](https://arxiv.org/abs/2604.01733) | 23,088 questions. nDCG@10: BM25 0.515, text-embedding-3-large 0.466, both fused by rank 0.551, plus Cohere rerank 0.683. HyDE 0.433, below plain embeddings. | BM25 beats strong embeddings there too. Reranking helps most. Its questions were rewritten to name company and year, so they are easier than ours. |
| [Multi-Reranker, 2411.16732](https://arxiv.org/abs/2411.16732) | A FinanceRAG challenge entry. Public leaderboard nDCG@10 0.640 over all datasets. Added keywords helped; "table only" was used on MultiHiertt. No separate MultiHiertt score. | Reranker chosen per dataset on the organisers' labels. Our own keywords and tables-only runs lost points. |
| [Hierarchical Reranking, 2607.27523](https://arxiv.org/abs/2607.27523) | Light reranker, then Qwen3-Reranker-8B: nDCG@20 0.726 to 0.792. Unit and abbreviation clean-up, tables as JSON. | The dataset list leaves out MultiHiertt. Reports nDCG@20, not @10. The large second reranker needs a GPU. |
| [Question decomposition, 2606.08577](https://arxiv.org/abs/2606.08577) | Splitting complex questions costs 1.6 to 4.3 points in the first search and adds 3.9 to 7.6 at reranking. | Matches our first-search result. The reranking half made no difference here (`r3_focus.py`). |
| [T-RAG, 2504.01346](https://arxiv.org/abs/2504.01346) | Groups tables by meaning, layout and words, then ranks by PageRank over links between similar tables. Multi-hop recall@10 62.5 against 55.0 for Table-E5 and 54.3 for TAPAS. | Its tables are mostly from Wikipedia, cut into pieces by the authors, and vague questions were filtered out. It has no BM25 row. Its grouping step keeps the right table for 84 to 96% of questions. The PageRank step is tested in `r3_graph.py`. |

**One inconsistency in FinAgent-RAG.** Its fine-tuned retriever is given Recall@5 82.34 in Table 13, but the full system, which uses that retriever,
is given 69.7 after its first round and 82.3 only after three (Table 11). Both are on FinQA. The settings may differ, but the paper does not say so in the parts
read, so the 9.7-point gain should not be taken as what one search would give.

None of these papers reports a separate MultiHiertt retrieval score.
