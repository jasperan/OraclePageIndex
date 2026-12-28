# Benchmark

63 questions about five annual reports of NVIDIA (fiscal 2022 to 2026, 631 pages), answered by a 12-billion-parameter
model on one GPU. It asks two things: does the search bring back the right figures, and is the answer right?

The questions, reference answers and key points come from
[PageIndex's NVIDIA benchmark](https://github.com/VectifyAI/PageIndex/tree/main/cookbook) (MIT). They and the filings
are downloaded by the script and checked against fixed hashes, not copied into this repository.

| | figures found | complete, correct answers |
|---|---:|---:|
| Plain RAG | 87% | 71% |
| **OraclePageIndex** | **92%** | **87%** |

A first run gave 71% and 81% for the answers. The gain in figures found is within noise.

## Figures found

46 of the 63 reference answers state figures that the question does not. The score is the share of those figures printed
in the 12 passages a system hands to the model, counting only passages of the right filings. This needs no judge. The
other 17 questions have no such figures and are left out.

| system | two years compared | no filing named | one fact | several facts | all | against `fixed` | better / worse | SQL ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | 10% | 7% | 8% | 7% | 8% | | | |
| `fixed` | 94% | 80% | 100% | 78% | 87% | | | 27 |
| `vector` | 100% | 90% | 100% | 76% | 90% | +3 (-4 to +10) | 4 / 3 | 31 |
| `plan+vector` | 94% | 100% | 92% | 90% | 93% | +6 (-3 to +15) | 7 / 2 | 28 |
| `plan+text` | 89% | 85% | 100% | 90% | 91% | +4 (-5 to +13) | 7 / 4 | 36 |
| `plan+graph` | 56% | 50% | 33% | 63% | 51% | -36 (-51 to -22) | 3 / 22 | 44 |
| `plan+text+vector` | 94% | 90% | 92% | 97% | 93% | +6 (-3 to +16) | 6 / 2 | 63 |
| **`full`** | 94% | 80% | 92% | 100% | 92% | +5 (-5 to +16) | 7 / 3 | 95 |

`random` is the average of 50 draws of 12 passages from the right filings: what chance alone would score.
Brackets are 95% bootstrap intervals of the paired difference, over questions.

## Answers

An answer is right if it states every key point of the reference and contradicts nothing in it. The systems without a
plan are given only the question.

| system | two years compared | no filing named | one fact | several facts | all | against `fixed` | better / worse | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | 69% | 73% | 94% | 50% | 71% | | | 10 |
| `vector` | 75% | 93% | 88% | 56% | 78% | +6 (-3 to +16) | 7 / 3 | 10 |
| **`full`** | 88% | 87% | 88% | 88% | 87% | +16 (+5 to +27) | 12 / 2 | 16 |

This is the second complete run. The first one gave `fixed` 71%, `vector` 76% and `full` 81%, or +10 (+0 to +21) for
`full`. In between, a bug in the linking of names was fixed. It changed no score under "Figures found", but `full` read
partly different passages for 23 of the 63 questions. The rest is the model: at temperature 0, but under a varying load
on the GPU, even `fixed` and `vector`, which read exactly the same passages, worded about 40% of their answers
differently. The intervals above cover the choice of questions, not this.

The 189 answers were shuffled and stripped of the system's name, then graded by two separate runs of Claude Opus
that did not see each other's work. They agreed on 367 of 369 key points and on the verdict of every answer. Where they
differed, the stricter reading counts. Both are the same model, so they can share a blind spot.

## The systems

| | |
|---|---|
| `fixed` | plain RAG: 1,400-character windows of the raw text with 200 overlap and the title of the filing, 12 nearest by vector |
| `vector` | the same question vector over the product's passages, which follow the outline and carry their headings and table units |
| `plan+...` | the model first turns the question into searches, each limited to the filings it names; then the named channels |
| `full` | the product: text, vector and graph, plus the table of contents for overview questions |

All use the same models, the same 12 passages of about the same size and the same prompt for the answer.

## Relations in the graph

100 of the 1,025 relations were drawn at random and graded by Claude Opus against the passage each was read from:
**77 right, 19 loose, 4 wrong**. "Loose" means the passage connects the two, but the relation is a stretch. The largest
group is countries where NVIDIA is taxed, recorded as places where it operates. Every claim and verdict is in
[results/relations.jsonl](results/relations.jsonl). This is precision only. Recall is visibly uneven: all five reports
name competitors, the graph has them from three.

## What the numbers do not show

- **They are optimistic for the product.** The design was adjusted on these questions: the weight of the graph, that very
  common entities are ignored, when the table of contents is opened. The prompt for answers changed after I had read 28
  of them. There is no held-out set.
- **46 questions are few.** One question is 2 points. Look at the intervals before comparing two rows.
- **A figure counts wherever it is printed.** A short one can turn up in the wrong table; `random` shows how often.
- **The graph adds little to questions about a single figure.** It earns its place in comparing editions, in following a
  name through a library and in showing why a passage was read, none of which is measured here.
- **The table of contents is hardly tested.** Few of these questions ask for an overview.
- **One company, one kind of document, one language.**
- **PageIndex's own published result on these questions cannot be compared.** It used a much larger hosted model and
  another judge.

## Run it

```bash
uv run python bench/nvidia_10k.py fetch        # filings and questions, about 6 MB
uv run oracle-pageindex init                   # the library must hold nothing else
uv run python bench/nvidia_10k.py index        # one to two hours
uv run python bench/nvidia_10k.py retrieval
uv run python bench/nvidia_10k.py answer
uv run python bench/nvidia_10k.py sheet        # answers in random order, without the system's name
uv run python bench/nvidia_10k.py report       # after grading
```

[results/](results) holds every answer, every verdict and the score of every question, with a hash of the code that
produced them.
