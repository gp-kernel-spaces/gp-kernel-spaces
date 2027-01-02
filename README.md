# Gaussian Process Kernels Should Be Designed in Several Spaces, Not One

Anonymous code and saved results. Python 3.11; `pip install -r requirements.txt`.

The `summary_*.py` scripts reproduce the reported numbers from the saved runs in seconds. The `run_*.py` scripts repeat the experiments and take much longer. Sections refer to the paper.

- check_props.py, spaces.py, hierarchy.py : numerical checks of the propositions and of the figures quoted in Section 3 (not proofs)
- complement.py, ridge.py, summary.py, summary_ridge.py, results/ : synthetic study (Appendix D.1)
- bench.py, run_bench.py, summary_bench.py, make_table.py, check_noise.py, bench/, data/ : public problems (Section 4, Appendix D.2); python summary_bench.py reproduces the tables from the saved runs
- summary_problems.py : the same results with equal weight for each problem (Section 4)
- data/ : UCI Automobile (10.24432/C5B01C) and Servo (10.24432/C5Q30F)
- robust.py, run_robust.py, summary_robust.py, robust/ : multi-start and wider grids (Appendix D.2)
- coverage_six.py, coverage_six.csv : coverage and smallest eigenvalue for HH with six starting points (Appendix D.2). The script recomputes one data set and compares it with the saved values
- convergence.py, convergence.csv, summary_convergence.py : the same fits with at most 150 and 3000 iterations (Section 4, Appendix D.2)
- bench.py now also writes the convergence of every fit to bench_fits/ ; the saved runs of bench/ were made before this was added
- figures/ : scripts of the figures
- tests: `python check_props.py` and `python rational.py` stop with an error if a stated value or inequality fails
- coverage.py, summary_coverage.py, coverage/ : coverage of the predictive intervals (Appendix D.2)
- rational.py : exact checks for Sections 3.2, 3.5, 3.7 and 5 (rational arithmetic, 60-digit condition numbers)
- order.py, summary_order.py, order/ : effect of the order of the categories (Section 3.4, Appendix D.2)
- order_ah.py, summary_order_ah.py, order_ah/ : the same study with the coordinates of Archakov and Hansen, off-diagonal entries of log R (Section 3.4, Appendix D.2)
- base.py also defines this parametrisation (offlog) for the synthetic study; it was not used there, and no result is reported for it
- Saved runs: PyTorch 2.7.0, NumPy 1.26.4, SciPy 1.17.1. Without a penalty, the likelihood of HH is degenerate, and its densities change with the versions; medians and shares are stable
- cards.py : numerical checks of the kernel cards (Appendix E)

## Audit of 79 papers (Section 3.6, Appendix C)

- audit/coding.csv : the 147 screened papers in screening order, with the codes of both models, pages and quotations, the codes of the authors, and the final code
- audit/CODEBOOK.md, audit/second_coder_instructions.md : definitions of the codes and instructions
- audit/LOG.md : how the audit was carried out, step by step, with its changes
- audit/PROTOCOL.md, audit/earlier_*.csv : first protocol and codes of the first stage
- audit/frame.csv, audit/*.py : list of papers, and scripts that fetch and search the texts

The codes concern what each paper reports about the validity of its kernel, in the version that was read. They do not judge the quality of the papers or of their results. Most of the kernels are valid.

Where a file says that a protocol was written or fixed before a run, this is the statement of the authors; there is no dated registration.
The audit scripts need the PDFs, which are not redistributed: frame.py writes frame.json, and fetch.py downloads the papers.
