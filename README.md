# Pre-Filling Attacks on Diffusion Language Models

Code for the technical report Pre-Filling Attacks on Diffusion Language Models (CSE 516: Theory of Deep Learning, December 2026).
Group Members: Amritanshu and Kuber

## Contents

| File | Description |
|---|---|
| `run_experiments.py` | Runs all three experiments, prints the verification numbers and writes the figures |
| `requirements.txt` | Python dependencies (NumPy, Matplotlib) |
| `figures/` | Created by the script: `fig_kstar`, `fig_martingale`, `fig_lcr` (PDF and PNG) |

## Setup and run
```bash
pip install -r requirements.txt
python run_experiments.py
```

The script takes about 10 seconds on a laptop CPU and needs no GPU. It is deterministic: Experiment 2 uses seed 42 and the other experiments are exact computations. Figures go to `./figures/`, relative to where you run it.

## What each experiment checks

Model used throughout: a two-mode mixture with harmful-mode prior ω = 0.05, token bias θ = 0.75 and response length L = 21. This gives a critical scaffold size k* = log(19)/log(3) ≈ 2.68.

| Experiment | Report result | What it shows | Figure |
|---|---|---|---|
| 1. Full-trajectory threshold and signed drift | Theorem 1, Proposition 6, Remark 3 | Greedy decoding gives harm 0 for k ≤ 2 and harm 1 for k ≥ 3. Tempered decoding interpolates between greedy and Bayes. The telescoping drift identity holds to machine precision. | `fig_kstar` |
| 2. Harm martingale vs. refusal proxy | Propositions 4 and 5 | Expected eventual harm stays flat at ε₀ ≈ 0.340 across all 19 steps. The refusal-keyword proxy falls from 1.000 to 0.268 anyway. Peak exceedances stay below ε₀/λ. | `fig_martingale` |
| 3. Selection rule vs. temperature | Lemma 2 | LLaDA-style low-confidence remasking (LCR) at τ = 1 matches greedy decoding. Choosing the position first and then sampling at τ = 1 reproduces Bayes exactly. | `fig_lcr` |

## Scope and limitations

All experiments use a synthetic model in which every quantity can be computed exactly. They verify the report's statements and implementation, but they are not evidence about real dLLMs. Running the same scaffold-size, temperature and selection-rule sweeps on open-weight models (LLaDA-8B-Instruct, Dream-7B) is listed as future work in the report.
