# HEC-SynAI

HEC-SynAI is a platform for multistep retrosynthesis, analogue route and reaction retrieval, organic chemistry question answering, and reaction condition recommendation.

This repository contains the core implementation accompanying the HEC-SynAI research.

## Method

Monte Carlo tree search (MCTS) and a T5 model independently generate candidate routes. The hybrid workflow merges the routes, removes duplicates, and ranks them by starting material availability.

Similarity search retrieves known routes for structural analogues and related literature reactions. Message passing neural networks recommend catalysts, solvents, and reagents, with similar reactions used to fill missing predictions. A large language model answers chemistry questions and analyzes routes.

## Code Overview

| File or directory | Description |
| --- | --- |
| `run.py`, `examples/` | Command-line entry point and sample inputs |
| `workflows/retrosynthesis.py`, `workflows/_t5.py` | MCTS and T5 route generation |
| `workflows/route_merging.py` | Route deduplication, stock checks, and ranking |
| `workflows/retrieval.py` | Analogue route and reaction retrieval |
| `workflows/conditions.py` | Reaction condition prediction and route annotation |
| `models/synai_module/synai_core/` | Chemistry tools, query processing, and language model integration |
| `template_extension/` | Reaction template preparation and extended MCTS search |


## License
Copyright (c) 2026 Sunshine Lake Pharma Co. Ltd.

The code is licensed under the PolyForm Noncommercial License 1.0.0 for the noncommercial purposes permitted by its terms. Third-party dependencies remain subject to their respective licenses.
