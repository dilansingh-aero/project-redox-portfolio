"""Report the separate synthetic Pearson experiment, including simulation error."""

from analysis.nrf2_design import simulate_panel_precision


def main() -> None:
    for rho in (0.0, 0.2, 0.3):
        result = simulate_panel_precision(
            100,
            (rho, 0.0, 0.0, 0.0),
            repetitions=5000,
            seed=20261215,
            between_compound_correlation=0.4,
            missingness=(0.05, 0.10, 0.20, 0.15),
        )
        if rho == 0:
            rate = result["probability_any_holm_rejection"]
            mcse = result["probability_any_holm_rejection_monte_carlo_se"]
            print(f"Synthetic null, any rejection: {rate:.4f} (MCSE {mcse:.5f})")
        else:
            rate = result["per_compound_holm_rejection_probability"][0]
            mcse = result["per_compound_holm_monte_carlo_se"][0]
            print(f"Synthetic r={rho}, first outcome: {rate:.4f} (MCSE {mcse:.5f})")


if __name__ == "__main__":
    main()
