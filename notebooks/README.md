# Notebooks

One starter notebook per week of the [4-week roadmap](../roadmap/4-week-crash.md). Each has TODO cells and `assert` checks, so you know when an implementation is right. Do them on the weekend build days, and peek at the [solutions](solutions) only after a real attempt.

| Week | Notebook | Solution |
|---|---|---|
| 1 | [Math & classical ML from scratch](W1_math_classical_ml.ipynb) | [solution](solutions/W1_math_classical_ml_solution.ipynb) |
| 2 | [Deep learning & computer vision](W2_deep_learning_cv.ipynb) | [solution](solutions/W2_deep_learning_cv_solution.ipynb) |
| 3 | [Transformers, RAG, LoRA & agents](W3_llm_rag_agents.ipynb) | [solution](solutions/W3_llm_rag_agents_solution.ipynb) |
| 4 | [ML coding interview drill](W4_ml_coding_interview.ipynb) | [solution](solutions/W4_ml_coding_interview_solution.ipynb) |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install numpy scipy scikit-learn torch matplotlib jupyter
jupyter notebook
```

A CPU is enough for every core exercise. Optional extras are noted inside each notebook.
