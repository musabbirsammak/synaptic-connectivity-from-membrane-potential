# Bypassing event detection: model-based inference of synaptic connectivity from membrane potentials

Code for the study of the same title (manuscript in preparation).

The study asks when a neuron model helps to infer synaptic connectivity from recorded membrane potentials. It compares two physics-informed estimators with the event-based method MCLRL of Nieus et al. (2022):

- **Residual regression** uses the neuron model to predict how each neuron's membrane potential would change without synaptic input. The difference between this prediction and the recorded change is explained, by non-negative lasso regression, as a sum of conductance-based synaptic currents. The regression weights are the synaptic conductances, and the sign of each connection follows from the reversal potential of the presynaptic neuron.
- **Differentiable simulation** simulates the network with candidate conductances and adjusts them by gradient descent (JAX) until the simulated membrane potentials match the recorded ones.
- **MCLRL** (multi-class logistic regression with L1 penalty) is given either the true PSP events from the simulation, as in Nieus et al. (2022), or events detected from the voltage by template matching or by a derivative threshold.

Ground-truth networks are simulated with FitzHugh–Nagumo (FHN) or Hodgkin–Huxley (HH) neurons and kinetic synapses. Every experiment is described by one YAML file in `configs/`, and every result can be traced to its config, a git commit and a random seed.

## Repository layout

```
synconn/                 the Python package
  networks.py            random, Gaussian and 4-cluster topologies, E/I types, weights
  models.py              FHN and HH neurons and kinetic synapses (NumPy and JAX)
  recording.py           on-disk format shared by all simulators and methods
  preprocess.py          model units; voltage map and time scale for a mismatched model
  sim/                   network simulators, true and detected PSP events,
                         instrumental noise and IPSP-to-EPSP misclassification
  methods/
    mclrl.py             MCLRL baseline
    residual.py          residual regression
    diffsim.py           differentiable simulation
  eval/
    metrics.py           MCC (excitatory, inhibitory, all), TPR/FPR, sign errors, partial AUC
    select.py            selection of the penalty λ without the ground truth (Dale's rule, gap rule, ...)
    bias.py              false positives versus voltage correlation
  bench.py               experiment runner (networks × conditions × repetitions × methods)
  analysis.py            per-network aggregation, Wilcoxon tests with Holm correction, figures
configs/                 one YAML file per experiment
scripts/                 command-line entry points (see below)
sim_nest/                Hill–Tononi simulator in NEST (separate environment, see below)
tests/                   tests of simulators, methods, metrics and gradients
```

## Installation

The results were produced with Python 3.14.11. Create an environment and install the exact package versions used for the paper:

```bash
python -m venv infer && source infer/bin/activate
pip install -r requirements-lock.txt
```

`requirements.txt` lists the same packages with minimum versions only; use it if you want newer versions. For an NVIDIA GPU, install the CUDA build of JAX instead of `jax[cpu]`; only differentiable simulation uses JAX.

## Quick check

```bash
pytest -q                                              # 15 tests, under a minute
python scripts/run_benchmark.py configs/00_smoke.yaml --jobs 2
python scripts/analyze.py configs/00_smoke.yaml
```

The smoke experiment runs MCLRL, residual regression and differentiable simulation on 2 small networks. It took about 30 seconds on 2 CPU cores and writes its results to `results/00_smoke/`.

## Reproducing the paper's results

The paper reports six experiments:

| Config | Question |
|---|---|
| `01b_reproduce_mclrl_fhn` | Does our MCLRL reproduce Nieus et al. (2022) under instrumental noise and IPSP misclassification? |
| `04_noise` | How does observation noise on the voltage affect each method? |
| `06_recording_length` | How much recording does each method need? |
| `07_synchrony` | Do shared input and stronger coupling hurt inference? |
| `08_subsampling` | What happens when only part of a 100-neuron network is observed? |
| `10_mismatch_hh` | Does the FHN model still work on Hodgkin–Huxley recordings? |

**1. Run the experiments.** For each config:

```bash
python scripts/run_benchmark.py configs/04_noise.yaml --jobs 4
```

The ground-truth networks are simulated on first use and cached in `data/`. Each job (one network, condition and repetition) writes one file to `results/<experiment>/rows/`, together with a copy of the config (`config.yaml`) and the git commit (`git_commit.txt`). Finished jobs are skipped, so the same command resumes an interrupted run. On a SLURM cluster, `slurm_array.sh` runs one experiment as an array job:

```bash
sbatch --array=0-49 slurm_array.sh configs/04_noise.yaml
```

**2. Build the tables and figures.**

```bash
python scripts/make_results.py
```

This analyses all six experiments and writes:

- `paper/tables/*.tex`: the LaTeX tables: for each experiment the MCC of each method (`<experiment>_mcc.tex`) and, except for `01b`, the paired tests (`<experiment>_tests.tex`), plus the activity of the simulated networks (`simulation_stats.tex`);
- `paper/figures/*.pdf`: the figures, with a `.png` copy of each;
- `paper/results_numbers.md`: every number shown in the tables, as plain text.

To analyse one experiment only, run `python scripts/analyze.py configs/<experiment>.yaml`. It writes CSV files, a LaTeX table and figures to `results/<experiment>/analysis/`. If these CSV files already exist, `python scripts/make_results.py --no-analyze` rebuilds the tables and figures from them without re-running the analysis.

### How the statistics are done

The experimental unit is the network: repetitions are averaged within a network first. For each method, λ is chosen without the ground truth by a rule fixed in the config before the runs (Dale's rule for MCLRL, the gap rule for the conductance-based estimators). Methods are compared with paired Wilcoxon signed-rank tests over networks. The comparisons decided in advance (`analysis.primary` in each config) form the confirmatory family, and Holm's correction is applied within it.

## Other experiments

`configs/` also holds experiments that are not in the current manuscript: matched-model checks (`02_matched_fhn`, `02_matched_hh`), a pilot benchmark (`03_pilot_benchmark`), IPSP misclassification (`05_misclassification`), network topology (`09_topology`), weight heterogeneity (`12_weight_heterogeneity`) and a reduced recording-length run (`demo_recording_length`). They run with the same commands.

`01_reproduce_mclrl_ht` and `11_mismatch_ht` use Hill–Tononi networks, which are simulated with NEST in a separate environment by `sim_nest/nest_ht.py` (see `run_ht_sims.sh`). This simulator has not been tested yet.

`scripts/simulate.py` simulates networks from a config and prints their firing rates and correlations. `scripts/regime_map.py` maps firing rate and voltage correlation over coupling strength and shared input; the config `07_synchrony` refers to it for choosing its levels.

## Data

The simulated recordings (`data/`) and the per-job results (`results/*/rows/`) are not stored in this repository. Both are regenerated by the commands above from the seeds in the configs.

## Citation

If you use this code, please cite:

> Sammak, M. H. Bypassing event detection: model-based inference of synaptic connectivity from membrane potentials. Manuscript in preparation, 2026.

The MCLRL baseline follows:

> Nieus, T., Borgonovo, D., Diwakar, S., Aletti, G., and Naldi, G. (2022). A multi-class logistic regression algorithm to reliably infer network connectivity from cell membrane potentials. *Frontiers in Applied Mathematics and Statistics*, 8, 1023310. https://doi.org/10.3389/fams.2022.1023310

## License

MIT; see [LICENSE](LICENSE).
