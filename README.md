# synconn-connectivity

Code for the study **"Physics-informed inference of synaptic connectivity from
membrane potentials"**: a benchmark of conductance-based, physics-informed estimators against MCLRL (Nieus et al., *Front. Appl. Math. Stat.* 2022).

Everything from ground-truth simulation to the paper's figures, tables and paired
statistics is here. Every experiment is one YAML file; every result is traceable to a config, a git commit and a seed.

## Layout

```
synconn/
  networks.py        random / Gaussian / 4-cluster topologies, E/I, weights
  models.py          FHN and HH neuron + kinetic-synapse equations (NumPy and JAX)
  recording.py       the on-disk data format shared by all simulators and methods
  preprocess.py      model units, affine voltage map + time scale for mismatched models
  sim/               FHN and HH network simulators, ground-truth / detected events,
                     instrumental noise and IPSP->EPSP misclassification (paper Sec. 3.2)
  methods/
    mclrl.py         MCLRL baseline (batched FISTA; scikit-learn reference kept)
    residual.py      equation-error residual regression (non-negative lasso, grey-box
                     nuisance, known or inferred E/I, blind time-scale selection)
    diffsim.py       output-error differentiable simulation (JAX, multiple shooting)
  eval/
    metrics.py       MCC(exc/inh/all), TPR/FPR, sign errors, pAUC, Dale precision index
    select.py        blind lambda: Dale, held-out, BIC(n_eff), stability selection, Otsu gap
    bias.py          Das & Fiete correlation-bias check
  bench.py           experiment runner (networks x conditions x reps x methods)
  analysis.py        per-network aggregation, Wilcoxon + Holm, bootstrap CIs, figures
configs/             one YAML per experiment
scripts/             run_benchmark.py, analyze.py, simulate.py, regime_map.py
tests/               simulator, method, metric and gradient checks
```

## Install

```bash
python -m venv infer && source infer/bin/activate
pip install -r requirements-lock.txt   # exact versions used for the paper
# or, for the latest compatible versions: pip install -r requirements.txt
```

## Quick start

```bash
pytest -q                                              # ~2 min
python scripts/run_benchmark.py configs/00_smoke.yaml  # ~10 min on a laptop CPU
python