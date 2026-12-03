# Technical Explanation — StructVQA Factory

## 1. Problem Motivation & Practical Impact

AEC governance relies on verifying floorplans, rebar cross-sections, schedule S-curves, and weighbridge challans before releasing construction escrow payouts. Frontier VLMs frequently shortcut wall topology, miscount bars, or drop multi-step arithmetic. **StructVQA Factory** decouples parametric scene synthesis from rendering and symbolic verification to evaluate these exact failure modes without static dataset leakage.

## 2. System Architecture & Visual Grounding

1. **Scene-Graph-First Synthesis:** Seeded generators construct a Pydantic `SceneGraph`, render a high-DPI `matplotlib` diagram, and compute ground truth via an independent symbolic solver (`solve_by_family`).
2. **100% Self-Contained Visual Rules:** Every required threshold and constant (minimum clear width, clear cover, pi = 3.1416, concrete density 2400 kg/m^3, CPWD Clause 42 penalty) is printed inside the image title block.
3. **Resilient Multi-Provider Runner:** Supports exponential backoff, incremental JSON checkpointing, and additive evaluation across Gemini, Blind Text-Only baselines, AWS Bedrock, OpenAI, OpenRouter, NVIDIA NIM, and Groq.

## 3. Validation Gates & Mutation Testing Evidence

- **5 Offline Gates:** `image_artifact`, `legibility_no_overlap`, `visual_grounding`, `no_prompt_leakage`, and `programmatic_ground_truth`.
- **Mutation Suite (`validation_evidence/mutation_report.json`):** `20/20` (`100.0%`) killed across all `4` families.
- **Coverage:** 39 family x subtype x difficulty combinations verified offline in `tests/test_mutations.py`.

## 4. Model Evaluation Findings (24 Tasks)

| Model | Overall | Avg Latency | Architectural Floorplan | Challan Audit | Rebar Section | Scurve Chart | Easy | Medium | Hard | Failure Taxonomy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `blind:gemini-3.1-flash-lite` | **12.5%** (3/24) | 30010 ms | 0.0% | 16.7% | 16.7% | 16.7% | 25.0% | 12.5% | 0.0% | `CROSS_PANEL_ARITHMETIC_ERROR` (7), `CHART_GRID_READING_ERROR` (5), `SPATIAL_GRAPH_ERROR` (3), `VISUAL_COUNTING_ERROR` (3), `SPEC_RULE_GROUNDING_ERROR` (3) |
| `gemini:gemini-3.1-flash-lite` | **91.7%** (22/24) | 10106 ms | 66.7% | 100.0% | 100.0% | 100.0% | 100.0% | 87.5% | 87.5% | `SPATIAL_GRAPH_ERROR` (2) |
| `gemini:gemini-3.5-flash-lite` | **79.2%** (19/24) | 2548 ms | 50.0% | 66.7% | 100.0% | 100.0% | 100.0% | 62.5% | 75.0% | `SPATIAL_GRAPH_ERROR` (3), `CROSS_PANEL_ARITHMETIC_ERROR` (2) |

### Concrete Vision Failure Cases

- **`f1_floorplan_door_traversal_bfs_104`** (`medium`, `gemini:gemini-3.1-flash-lite`): Ground Truth = `4`, Predicted = `2`, Failure Type = `SPATIAL_GRAPH_ERROR`.
- **`f1_floorplan_door_traversal_bfs_120`** (`hard`, `gemini:gemini-3.1-flash-lite`): Ground Truth = `5`, Predicted = `3`, Failure Type = `SPATIAL_GRAPH_ERROR`.
- **`f1_floorplan_door_traversal_bfs_104`** (`medium`, `gemini:gemini-3.5-flash-lite`): Ground Truth = `4`, Predicted = `2`, Failure Type = `SPATIAL_GRAPH_ERROR`.
- **`f4_challan_escrow_hold_inr_107`** (`medium`, `gemini:gemini-3.5-flash-lite`): Ground Truth = `19500`, Predicted = `24540`, Failure Type = `CROSS_PANEL_ARITHMETIC_ERROR`.
- **`f1_floorplan_perimeter_column_count_108`** (`hard`, `gemini:gemini-3.5-flash-lite`): Ground Truth = `3`, Predicted = `4`, Failure Type = `SPATIAL_GRAPH_ERROR`.
- **`f4_challan_escrow_hold_inr_119`** (`medium`, `gemini:gemini-3.5-flash-lite`): Ground Truth = `8200`, Predicted = `11560`, Failure Type = `CROSS_PANEL_ARITHMETIC_ERROR`.
- **`f1_floorplan_door_traversal_bfs_120`** (`hard`, `gemini:gemini-3.5-flash-lite`): Ground Truth = `5`, Predicted = `2`, Failure Type = `SPATIAL_GRAPH_ERROR`.

## 5. Declared Tools & Models

- **Stack:** Python 3.11, Matplotlib (`Agg`), Pillow, Pydantic v2, Pytest, Docker (`python:3.11-slim`).
- **Models Evaluated:** `blind:gemini-3.1-flash-lite`, `gemini:gemini-3.1-flash-lite`, `gemini:gemini-3.5-flash-lite`.
- **Development Tools:** AI coding assistants (Gemini / Antigravity IDE) were used for scaffolding, test automation, and documentation; all generators, solvers, mutation tests, and evaluations were executed and verified locally.
