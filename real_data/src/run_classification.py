from pathlib import Path
from config import CLASSIFICATION_DATASETS
from experiment import run_task
from plot_results import make_summary_figure

def main(output_dir="results_classification", n_permutations=200, n_trials=50, predictive_sample_cap=None, node_fast_check=False):
    summary, results = run_task(
        task="classification",
        registry=CLASSIFICATION_DATASETS,
        output_dir=output_dir,
        n_permutations=n_permutations,
        n_trials=n_trials,
        predictive_sample_cap=predictive_sample_cap,
        node_fast_check=node_fast_check,
    )
    results_csv = Path(output_dir) / "classification_all_results.csv"
    if results_csv.exists():
        make_summary_figure(results_csv=results_csv, feature_root=output_dir, task="classification", output_dir=output_dir)
    return summary, results

if __name__ == "__main__":
    main()
