"""
main.py – Stage I & II experiments
Runs parameter studies and selection-method comparisons,
prints a summary table, and saves convergence plots.
"""

import os
import statistics
import matplotlib.pyplot as plt
from genetic_algorithm import GeneticAlgorithm, multi_run, fitness

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_RUNS = 10          # runs per configuration (raise to 30 for final report)
GENERATIONS = 300
BITS = 18
ACCURACY = 0.001     # required x-accuracy


# ──────────────────────────────────────────────────────────────
# Helper: print a formatted results table
# ──────────────────────────────────────────────────────────────
def print_table(title: str, rows: list[dict]):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")
    header = f"{'Config':<30} {'Best x':>9} {'Best f':>10} {'Mean f':>10} {'Std f':>9}"
    print(header)
    print("-" * 65)
    for r in rows:
        print(
            f"{r['label']:<30} {r['best_x']:>9.5f} {r['best_f']:>10.6f}"
            f" {r['mean_f']:>10.6f} {r['std_f']:>9.6f}"
        )
    print("=" * 65)


# ──────────────────────────────────────────────────────────────
# Stage I – single best run demo
# ──────────────────────────────────────────────────────────────
def stage1_demo():
    print("\n[Stage I] Single run with tournament selection")
    ga = GeneticAlgorithm(
        pop_size=100,
        crossover_rate=0.8,
        mutation_rate=0.01,
        generations=GENERATIONS,
        bits=BITS,
        selection="tournament",
        elitism=True,
        seed=42,
    )
    x, f, history = ga.run()
    print(f"  Best x : {x:.6f}")
    print(f"  f(x)   : {f:.6f}")
    print(f"  Accuracy check (|x - best_known| < {ACCURACY}): ", end="")
    # approximate known best ≈ 2.3283
    known = 2.564032
    print("PASS" if abs(x - known) < ACCURACY else "FAIL")

    # convergence plot
    plt.figure(figsize=(7, 4))
    plt.plot(history)
    plt.title("Stage I – Convergence (tournament, single run)")
    plt.xlabel("Generation")
    plt.ylabel("Best fitness")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/stage1_convergence.png", dpi=120)
    plt.close()
    print(f"  Plot saved → {OUTPUT_DIR}/stage1_convergence.png")


# ──────────────────────────────────────────────────────────────
# Stage I – parameter sensitivity
# ──────────────────────────────────────────────────────────────
def stage1_parameter_study():
    rows = []

    # Population size
    for pop in [20, 50, 100, 200]:
        r = multi_run(
            n_runs=N_RUNS,
            pop_size=pop, crossover_rate=0.8, mutation_rate=0.01,
            generations=GENERATIONS, bits=BITS, selection="roulette", elitism=True,
        )
        rows.append({**r, "label": f"pop={pop}"})
    print_table("Population Size Study", rows)

    rows2 = []
    # Crossover rate
    for cr in [0.5, 0.7, 0.8, 0.95]:
        r = multi_run(
            n_runs=N_RUNS,
            pop_size=100, crossover_rate=cr, mutation_rate=0.01,
            generations=GENERATIONS, bits=BITS, selection="roulette", elitism=True,
        )
        rows2.append({**r, "label": f"cr={cr}"})
    print_table("Crossover Rate Study", rows2)

    rows3 = []
    # Mutation rate
    for mr in [0.001, 0.005, 0.01, 0.05]:
        r = multi_run(
            n_runs=N_RUNS,
            pop_size=100, crossover_rate=0.8, mutation_rate=mr,
            generations=GENERATIONS, bits=BITS, selection="roulette", elitism=True,
        )
        rows3.append({**r, "label": f"mr={mr}"})
    print_table("Mutation Rate Study", rows3)


# ──────────────────────────────────────────────────────────────
# Stage II – selection method comparison
# ──────────────────────────────────────────────────────────────
def stage2_selection_comparison():
    methods = ["roulette", "tournament", "rank", "sus"]
    rows = []
    all_histories = {}

    for method in methods:
        r = multi_run(
            n_runs=N_RUNS,
            pop_size=100, crossover_rate=0.8, mutation_rate=0.01,
            generations=GENERATIONS, bits=BITS, selection=method, elitism=True,
        )
        rows.append({**r, "label": method})
        # average convergence curve across runs
        avg_hist = [
            statistics.mean(r["histories"][run][gen] for run in range(N_RUNS))
            for gen in range(GENERATIONS)
        ]
        all_histories[method] = avg_hist

    print_table("Selection Method Comparison", rows)

    # Convergence comparison plot
    plt.figure(figsize=(8, 5))
    for method, hist in all_histories.items():
        plt.plot(hist, label=method)
    plt.title("Stage II – Selection Method Convergence (avg over runs)")
    plt.xlabel("Generation")
    plt.ylabel("Best fitness (avg)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/stage2_selection_comparison.png", dpi=120)
    plt.close()
    print(f"\n  Plot saved → {OUTPUT_DIR}/stage2_selection_comparison.png")

    # Box plot of final best-f values
    data = []
    labels = []
    for method in methods:
        r = next(row for row in rows if row["label"] == method)
        data.append(r["best_f_list"])
        labels.append(method)

    plt.figure(figsize=(7, 4))
    plt.boxplot(data, labels=labels)
    plt.title("Stage II – Final Fitness Distribution by Selection Method")
    plt.ylabel("Best fitness")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/stage2_boxplot.png", dpi=120)
    plt.close()
    print(f"  Plot saved → {OUTPUT_DIR}/stage2_boxplot.png")


# ──────────────────────────────────────────────────────────────
# Stage II – best chromosome finder (1-D)
# ──────────────────────────────────────────────────────────────
def stage2_best_chromosome():
    """Run the optimised GA config and report the best x with accuracy check."""
    print("\n[Stage II] Best chromosome search (1-D)")
    best_results = []
    for seed in range(20):
        ga = GeneticAlgorithm(
            pop_size=150,
            crossover_rate=0.85,
            mutation_rate=0.008,
            generations=500,
            bits=BITS,
            selection="tournament",
            elitism=True,
            tournament_k=5,
            seed=seed,
        )
        x, f, _ = ga.run()
        best_results.append((x, f))

    best_x, best_f = max(best_results, key=lambda t: t[1])
    mean_f = statistics.mean(r[1] for r in best_results)
    std_f  = statistics.stdev(r[1] for r in best_results)

    print(f"  Best x found : {best_x:.6f}")
    print(f"  f(best_x)    : {best_f:.6f}")
    print(f"  Mean f       : {mean_f:.6f}  ±  {std_f:.6f}")
    known = 2.564032
    ok = abs(best_x - known) < ACCURACY
    print(f"  Accuracy ({ACCURACY}) : {'PASS ✓' if ok else 'FAIL ✗'}")


# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 65)
    print("  Genetic Algorithm – Laboratory Project")
    print("  Stage I & II")
    print("=" * 65)

    stage1_demo()
    stage1_parameter_study()
    stage2_selection_comparison()
    stage2_best_chromosome()

    print(f"\nAll results saved in '{OUTPUT_DIR}/' directory.")
