# FahMai document question answering

Which passage should an assistant trust when two documents mention the same topic?

Super AI Engineer · [Explore the notebook](notebooks/main.ipynb)

## How reranking changes the evidence

Illustrative reranking: for “When does registration close?”, a general registration notice may rank first on keyword overlap. A second passage giving the closing date can move ahead once the reranker reads both passages with the question. The saved run wrote 100 answer choices to submission.csv (cell 29). It records no aggregate answer accuracy.

## Inside the hybrid retriever

![Two search lists feed up to 32 reranked passages and five final contexts.](figures/technical-detail.png)

The chunker budgets about 400 tokens per passage, counting its metadata prefix, and carries a trailing paragraph across chunk boundaries. BGE-M3 searches normalized passage embeddings for semantic matches. BM25 scores lexical overlap using Thai word segmentation, which gives exact terms another route into the candidate set.

Reciprocal rank fusion combines ranks from the two searches. A passage gains a contribution from each list in which it appears, with a smoothing constant of 60. The BGE cross-encoder then reads each question–passage pair together (up to 512 tokens per pair). Only its five highest-ranked passages go into the multiple-choice prompt. The saved submission contains 100 choices. Evaluating retrieval quality separately would require labels identifying the supporting passages.

## How it works

I worked on a multiple-choice question-answering challenge. Each question in questions.csv must be answered using passages from the accompanying knowledge base.

BGE-M3 finds passages with similar meaning and BM25 finds lexical matches. Reciprocal rank fusion nominates up to 32 passages. The cross-encoder reads the question alongside each passage and passes the top five to the answer model.

```mermaid
flowchart TD
    n0["Documents"]
    n1["Passage chunks"]
    n2["BGE-M3 dense retrieval"]
    n3["BM25 lexical retrieval"]
    n4["Reciprocal rank fusion"]
    n5["BGE cross-encoder"]
    n6["Evidence and answer choice"]
    n0 --> n1
    n1 --> n2
    n1 --> n3
    n2 --> n4
    n3 --> n4
    n4 --> n5
    n5 --> n6
```

## Challenge brief

The challenge knowledge base contains Thai Markdown files grouped into product specifications, store policies and store information. The last group covers branches, contact details and promotions. These are the passages the pipeline retrieves to answer questions in questions.csv.

Kaggle expects exactly 100 answers and awards credit for the correct choice. It uses 60% of questions for the public leaderboard and the remaining 40% for the private score. Retrieval matters because a passage can mention the right product yet omit the specific fact needed to distinguish two choices.

- [Kaggle challenge brief](https://www.kaggle.com/competitions/super-ai-engineer-s-6-fah-mai-rag-challenge-level-1) · [Kaggle data files](https://www.kaggle.com/competitions/super-ai-engineer-s-6-fah-mai-rag-challenge-level-1/data)
- [BGE-M3 model](https://huggingface.co/BAAI/bge-m3)

## Run the project

Place questions.csv and the knowledge_base directory under /content/data. Configure THAILLM_API_KEY and run the indexing, retrieval, reranking and submission sections in order on Colab.

[Main notebook](notebooks/main.ipynb)

Archived source: `FahMai_RAG_KBTG_bge-rerankeripynb`. Cell numbers refer to the saved notebook order.
