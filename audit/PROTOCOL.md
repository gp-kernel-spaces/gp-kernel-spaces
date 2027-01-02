# Audit protocol (abridged; written before any paper was read)
**Frame.** arXiv papers first submitted 2023-01-01 to 2026-12-26 whose abstract contains "Gaussian process(es)", "kernel(s)" or "covariance function(s)", and at least one structured-input term: categorical, mixed-variable(s), mixed variable(s), qualitative, conditional/hierarchical/tree-structured (search) space, graph(s), molecul*, manifold(s), Riemannian, string(s), permutation(s), "structured input(s)", "non-Euclidean".
**Order.** Random permutation, numpy seed 2027. Papers are screened in that order until 24 are included or 80 are screened.
**Inclusion.** The paper proposes, compares or uses as a main ingredient a covariance kernel ON structured inputs (categories, graphs, molecules, strings, sets, conditional spaces, manifolds). Excluded: kernels only on R^p; no full text.
**Items, each with a quotation and page.**
- V  Validity: positive definiteness of the kernel used. proved / cited / by construction / asserted without reason / not discussed / wrong
- S  Set reached: what the kernel can or cannot represent is stated (e.g. negative correlations, inclusion of another kernel, universality). yes / no
- A  Arbitrary choices: dependence of the parameters or embedding on order, rotation, scale or encoding is mentioned. yes / no / not applicable
- P  Prior or penalty on kernel parameters: none stated / on parameters without a reason in model terms / justified in model terms
- H  Harm: is there a statement that fails, or a conclusion that would change? none seen / doubtful / yes (argument required)
**Reading.** Two automatic text passes (keywords) then reading of the passages by one coder (AI assistant), not blind. No second human coder.
**Refutation.** Outcome (i) of Section 7 occurs if V is proved, cited or by construction in at least 90 % AND no harm is found AND S and A are reported in most papers.

# Deviations (after reading)
- 24 papers were included at rank 48, where screening stopped. 24 were excluded, most on the abstract.
- Items S, A and P were only searched by keywords. This is not reliable enough to count, and no number is reported for them.
- One coder (AI assistant), not blind, no second reading. The human authors should check at least the seven gaps.
- Scripts: checks.py, check16.py, check16b.py.
