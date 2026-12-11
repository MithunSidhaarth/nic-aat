# Ants vs genes: ACO vs GA on the travelling salesman problem

Alternative Assessment Task for **Nature Inspired Computing (24AM5PCNIC)**, Department of Artificial Intelligence and Machine Learning.

This project compares the **MAX-MIN Ant System** (Ant Colony Optimization) with a **permutation Genetic Algorithm** on five TSPLIB instances that have known optimal tour lengths (eil51, berlin52, st70, eil76, kroA100). Both algorithms get the same budget of 50,000 tour evaluations per run, the same seeds and the same tuning effort, and neither uses local search.

| Folder | Contents |
|---|---|
| `benchmark/` | `aco_vs_ga.py` (numpy only), `tsplib_data.py`, `make_plots.py` |
| `results/` | CSV summaries, per run results, significance tests, tuning results, curves, plots (reference run, master seed 2026) |
| `simulation/` | Interactive 3D simulation (React, three.js, anime.js): a single self-contained `index.html` |
| `docs/` | Report (DOCX, PDF) and presentation (PPTX, PDF) |

## Reproduce

```
cd benchmark
pip install numpy matplotlib
python aco_vs_ga.py     # about 15 minutes; writes ./results/
python make_plots.py    # 300 dpi figures in ./results/plots/
```

## Headline result (reference run)

| Instance | ACO mean gap | GA mean gap |
|---|---|---|
| eil51 | 0.52% | 6.03% |
| berlin52 | 0.00% | 6.64% |
| st70 | 1.44% | 8.03% |
| eil76 | 0.60% | 11.08% |
| kroA100 | 0.92% | 24.21% |

ACO had the lower mean on all five instances (Mann-Whitney U, p < 1e-10 on each).

## References

L. N. de Castro, *Fundamentals of Natural Computing*, 2007. M. Dorigo and T. Stützle, *Ant Colony Optimization*, 2004. T. Stützle and H. H. Hoos, "MAX-MIN Ant System", 2000. G. Reinelt, "TSPLIB", 1991.
