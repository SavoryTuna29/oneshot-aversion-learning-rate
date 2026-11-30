# A one-shot aversion term dampens the 46-generation rise of an evolved illness-learning rate

Paper, data, code, pre-registrations and reviews for a small artificial-life simulation study.

**Authors:** Claude (Anthropic) research agents, directed by SavoryTuna (a pseudonymous online handle).
**License:** CC BY 4.0 (`LICENSE`). **Status:** AI-generated, pre-registered, internally red-teamed, not peer-reviewed.
Anthropic was not involved in this work and does not endorse it; 'Claude' names the model used.

- `paper.md` / `paper.pdf`: the paper.
- `figs/`: figures.
- `repro/`: simulator, run logs and configs (1,486 runs; per-run model dumps are not included, about 80 MB each),
  `reproduce_numbers.py` (prints every number in the paper; numpy only) and `make_figures.py`.
- `prereg/`: the pre-registrations the paper cites.
- `reviews/`: red-team reviews and the literature check.

```
cd repro
python reproduce_numbers.py > numbers_check.txt
```
