# CAT bond pricing with Gamma losses

How accurately can a neural network price a catastrophe bond if it learns the probability of each payment and uses the contract's cash flows to compute the price? These scripts compare that approach with direct price prediction and exact valuation under a compound Poisson model with exponential losses (Gamma shape 1).

The experiment builds on [Sester and Xu, *Fast catastrophe bond valuation with neural-network surrogates*](https://arxiv.org/abs/2509.25899v2) and [the authors' notebooks](https://github.com/HuansangXu/CAT-bonds). The formal comparison uses exact labels on newly generated contracts. The paper used Monte Carlo labels.

## Quick check

Use Python 3.11 in a virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements_gamma_nn.txt
python gamma_exact_vs_mc_prices.py
```

The second command compares exact and Monte Carlo prices for the five Gamma contracts in Table 2. It uses 64 replications by default and requires only NumPy and SciPy. Pass `--save` to write a Markdown report.

## Compare the neural networks

For a smaller experiment with one split, run `python gamma_price_vs_survival_nns.py --labels exact`. The default sample contains 16,384 contracts. The shared module [gamma_contracts_to_labels.py](gamma_contracts_to_labels.py) generates payment dates, discount factors and exact targets.

For the 600,000-contract experiment, run the following commands in order. The first prepares the labels and splits. The second checks the price-supervised network on development data. The final three commands train models and can take hours. Use `--jobs 1` to reduce concurrent memory use.

```sh
python cross_validate_gamma_survival_nn.py
python gamma_price_supervised_survival.py --check
python cross_validate_gamma_survival_nn.py --run --jobs 2
python gamma_price_supervised_survival.py --run --jobs 2
python gamma_survival_convergence.py --run --jobs 2
```

The first training run fits the direct price network and selects a survival network using payment probabilities. The second selects a survival network using only bond prices. The last refits both selected survival networks with a 1,000-epoch limit and compares all three pricing models on the same 120,000 test contracts.

Generated data, weights and reports stay under `gamma_formal_600k/` for the full experiment. Open `gamma_formal_600k/survival_convergence_1000/comparison.md` for the final error tables. The repository contains source code and dependencies only. References in the scripts to separate research notes are optional reading.
