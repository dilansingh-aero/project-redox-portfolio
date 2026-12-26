# Synthetic methods showcase

This Python package illustrates a proposed statistical design with invented inputs. It contains no measured drug responses. The four outcomes in the simulations have no biological interpretation.

## Run locally

From the repository root, use Python 3.12 in a fresh virtual environment. The version list records the environment used for the portfolio check on macOS arm64. The figure commands replace the local PNG copies and also write SVG previews. No dataset download is required.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r showcase/requirements.txt -e './showcase[dev]'
python -m pytest showcase/tests -q
python showcase/scripts/check_panel.py
MPLBACKEND=Agg python showcase/scripts/generate_design_figure.py
MPLBACKEND=Agg python showcase/scripts/generate_lineage_adjusted_precision_figure.py --output assets/figures/lineage_adjusted_precision_synthetic.svg
```

## What to check

- The 47 tests cover score arithmetic, missing values, synthetic design and regression edge cases. The reference must be specified. The implementation assigns no score to incomplete rows.
- Figure 1 uses seeds 13 and 20261215. The simulated rejection fractions were 0.4883 and 0.0507. The pooled and residual correlations were 0.6417 and 0.0526.
- Figure 2 uses seeds 25, 23 and 24. Mean 95% interval widths were 0.5111, 2.7725 and 0.8232. The generator fits its own ordinary least squares model for the three illustrative scenarios. The analysis module adds safeguards for non-estimable cases.
- The separate Pearson experiment uses seed 20261215 and four tests with Holm adjustment. The observed fraction of runs with any rejection under the global null was 0.0512 here and 0.0508 in an earlier environment. For target correlations 0.20 and 0.30, first-outcome rejection rates were 0.2868 and 0.6930 here, compared with 0.2964 and 0.6802 earlier. These are finite simulation estimates. Fixed seeds do not guarantee identical multivariate draws on all platforms. See the [methods manuscript](../reports/synthetic-methods.pdf) for assumptions and Monte Carlo uncertainty.

## Attribution and terms

The [MIT license](LICENSE) covers the Python software, tests, generators and associated software documentation in this directory. Generated portfolio figures, reports and website content are outside that grant. External packages retain their own terms and are installed separately.

The 14-gene signature comes from Luo et al. (2024, DOI 10.1089/ars.2023.0409, PMID 39028025). The Python implementation uses the gene list and scoring approach documented in the [authors’ materials](https://github.com/gluo30/NRF2-/tree/c0dba7a73ef0e1480799721d55d7a045abdb3d83). The [upstream MIT notice](UPSTREAM-LICENSE.txt) is retained. No external gene-expression matrix or drug-response dataset is included.
