# Codebook: is the kernel shown to be valid?
Please code each paper on your own, before discussing it with anyone. About 10-20 minutes per paper.

**Question.** The paper uses a kernel on structured inputs (categories, graphs, molecules, sets, manifolds). Does it give a reason why this kernel is positive semidefinite?

1. Find the definition of the kernel on structured inputs. If there are several, take the one the paper proposes, otherwise the one used in the main experiment.
2. Search for: positive definite, semidefinite, PSD, valid, Mercer, Schoenberg. Read the passage around the definition too.
3. Give one code, the page, and an exact quotation.

| Code | Meaning |
|---|---|
| P | Proved in the paper |
| C | Cited: a reference is given for this kernel |
| B | By construction: inner product of features, function of a graph Laplacian, standard kernel of embedded points, sum or product of such kernels |
| I | Incomplete: no reason, a reason that is not sufficient, or a reason that covers another object than the one computed |
| S | Stated limits: the paper says that validity holds only under a condition or on a finite set, and claims no more |
| F | A stated rule or reason is false |

If you hesitate between B and I, ask: could a reader conclude in one step? If yes, B. Mark low certainty in case of doubt.
Do not judge the quality of the paper or of its results.

# Second question: is validity mentioned?
Answer it separately from the first question, for every paper.

**Question.** Does the text, references excluded, say anywhere that a kernel or covariance function has to be, or is, positive (semi)definite or valid? Equivalent terms count: PSD, Mercer, Bochner, Schoenberg, reproducing kernel.

- `yes`: give the page and an exact quotation.
- `no`: nothing found after a search of the whole text, appendices included.

Positive definite matrices used for something else (for example as data or as a metric) do not count.
