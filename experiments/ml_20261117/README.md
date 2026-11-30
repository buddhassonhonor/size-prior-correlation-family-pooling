# Reproducing the manuscript results

Use Python 3.13 with NumPy 2.4.3, SciPy 1.15.3, pandas 2.3.3, and Matplotlib 3.10.8. Run the following commands from the manuscript directory.

```powershell
python -m pip install numpy==2.4.3 scipy==1.15.3 pandas==2.3.3 matplotlib==3.10.8
$env:OPENBLAS_NUM_THREADS = '1'
python experiments/ml_20261117/evaluate.py --compas downloads/compas-scores-two-years.csv --car downloads/car.data --wine-red downloads/winequality-red.csv --wine-white downloads/winequality-white.csv
python experiments/ml_20261117/plot_figures.py
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Download the inputs into `downloads/` or pass their locations via the command-line options.

- [ProPublica COMPAS CSV](https://github.com/propublica/compas-analysis/blob/master/compas-scores-two-years.csv)
- [UCI Car Evaluation](https://archive.ics.uci.edu/dataset/19/car+evaluation)
- [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality). The runs also accept the headerless CSV mirror of the UCI files. [Wine Quality CSV mirror](https://github.com/jbrownlee/Datasets)

`results.csv` records each main fit, including the selected parameters and partition sizes. `summary.csv` aggregates within task. `table1_main_comparison.csv` aggregates task means within setting. The remaining CSVs report the fixed-penalty ablation, sensitivity analyses, case study, validation-rule and matched-selection controls, exact-copy and family-size interventions, cap sensitivity, and role interventions under the size-prior selector. Input SHA-256 hashes are recorded in the results summary. Original UCI Wine Quality files and the converted CSV mirror use different delimiters.
