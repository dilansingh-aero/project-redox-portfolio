# Project Redox 2

[Explore the portfolio](https://dilansingh-aero.github.io/project-redox-portfolio/) · [Methods manuscript](reports/synthetic-methods.pdf) · [Summer AI research report](reports/summer-research.pdf) · [Run the code](showcase/README.md)

**All results are synthetic.** This project examines how repeated measurements, cell lineage and variation in scores can affect statistical conclusions in a hypothetical drug screen. We have no biological findings or clinical recommendations. The proposed NRF2 study remains on hold.

## What the examples show

- Counting 96 correlated measurements as independent produced far more false positives than using the 12 model means.
- Differences between four simulated groups created a pooled correlation even though the within-group values were generated independently.
- At a fixed model count, less variation within groups widened the confidence intervals in a lineage-adjusted regression.

The 14-gene score from Luo et al. (2024, PMID 39028025) was tested separately with invented expression values. The statistical simulations generate scores directly. They cannot establish a biological association or determine the power of a real study.

## Reproducibility and review

The [Python showcase](showcase/README.md) includes 47 synthetic tests, both figure generators and a separate four-outcome Pearson simulation. Both figures reproduced exactly in the release check. The Pearson simulation produced slightly different estimates across environments. The [methods manuscript](reports/synthetic-methods.pdf) reports both sets of estimates and their Monte Carlo uncertainty.

Both reports are unreviewed portfolio editions. AI tools assisted with software, testing, review, writing and site preparation. This work carries no claim of institutional endorsement or peer review.

## Rights and privacy

The [MIT license](showcase/LICENSE) applies only to the software and its documentation under `showcase/`. See the [upstream notice](showcase/UPSTREAM-LICENSE.txt) for the published gene list and scoring approach. Dependencies are installed separately under their own licenses. The website, reports, figures and other portfolio content are all rights reserved. No license to third-party materials is implied.

The static site uses system fonts and has no tracking scripts, forms or analytics. [GitHub Pages](https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages) logs IP addresses for security. [SHA-256 checksums](SHA256SUMS.txt) cover the release files other than the manifest itself.
