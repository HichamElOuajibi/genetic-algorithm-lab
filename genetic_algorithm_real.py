"""
Genetic Algorithm – Stage I & II
Supports: Roulette, Tournament, Rank, SUS selection methods.
Includes elitism, convergence history, multi-run statistics.
"""

import random
import math
import statistics


# ──────────────────────────────────────────────
# Objective function  f(x) on [1.5, 3.5]
# ──────────────────────────────────────────────
def fitness(x: float) -> float:
    """Objective function to be maximised."""
    return 1 + (math.exp(x) * math.sin(math.pi * x) - 1) / x


# ──────────────────────────────────────────────
# Main GA class
# ──────────────────────────────────────────────
class GeneticAlgorithm:
    """
    Classical Genetic Algorithm with configurable parameters.

    Parameters
    ----------
    pop_size       : number of chromosomes in the population
    crossover_rate : probability of performing crossover  [0, 1]
    mutation_rate  : per-bit mutation probability         [0, 1]
    generations    : maximum number of generations
    bits           : chromosome length (binary encoding)
    selection      : 'roulette' | 'tournament' | 'rank' | 'sus'
    elitism        : if True, best chromosome is copied to next generation
    tournament_k   : tournament size (used when selection='tournament')
    seed           : random seed for reproducibility (None = random)
    """

    def __init__(
        self,
        pop_size: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.01,
        generations: int = 500,
        bits: int = 18,
        selection: str = "roulette",
        elitism: bool = True,
        tournament_k: int = 3,
        seed: int | None = None,
    ):
        self.pop_size = pop_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.generations = generations
        self.bits = bits
        self.selection = selection
        self.elitism = elitism
        self.tournament_k = tournament_k
        self.low = 1.5
        self.high = 3.5

        if seed is not None:
            random.seed(seed)

    # ── encoding / decoding ───────────────────
    def decode(self, chromosome: list[int]) -> float:
        """Binary chromosome → real value in [low, high]."""
        n = int("".join(map(str, chromosome)), 2)
        return self.low + (n / ((2 ** self.bits) - 1)) * (self.high - self.low)

    def create_population(self) -> list[list[int]]:
        return [
            [random.randint(0, 1) for _ in range(self.bits)]
            for _ in range(self.pop_size)
        ]

    def evaluate(self, pop: list[list[int]]) -> tuple[list[float], list[float]]:
        xs = [self.decode(c) for c in pop]
        fs = [fitness(x) for x in xs]
        return xs, fs

    # ── selection methods ─────────────────────
    def _roulette(self, pop, fit):
        """Fitness-proportionate (Roulette Wheel) selection."""
        s = sum(fit)
        r = random.uniform(0, s)
        cur = 0.0
        for c, f in zip(pop, fit):
            cur += f
            if cur >= r:
                return c[:]
        return pop[-1][:]

    def _tournament(self, pop, fit):
        """Tournament selection."""
        ids = random.sample(range(len(pop)), self.tournament_k)
        best = max(ids, key=lambda i: fit[i])
        return pop[best][:]

    def _rank(self, pop, fit):
        """Rank-based selection (linear ranking)."""
        n = len(pop)
        # rank 1 = worst, rank n = best
        order = sorted(range(n), key=lambda i: fit[i])
        ranks = [0] * n
        for rank, idx in enumerate(order, start=1):
            ranks[idx] = rank
        total = n * (n + 1) / 2
        r = random.uniform(0, total)
        cur = 0.0
        for c, rk in zip(pop, ranks):
            cur += rk
            if cur >= r:
                return c[:]
        return pop[-1][:]

    def _sus(self, pop, fit, n_select: int = 1):
        """Stochastic Universal Sampling – returns one individual."""
        s = sum(fit)
        step = s / n_select
        start = random.uniform(0, step)
        pointers = [start + i * step for i in range(n_select)]
        selected = []
        for ptr in pointers:
            cur = 0.0
            for c, f in zip(pop, fit):
                cur += f
                if cur >= ptr:
                    selected.append(c[:])
                    break
        return selected[0] if selected else pop[-1][:]

    def select(self, pop, fit):
        """Dispatch to the chosen selection method."""
        method = self.selection.lower()
        if method == "tournament":
            return self._tournament(pop, fit)
        elif method == "rank":
            return self._rank(pop, fit)
        elif method == "sus":
            return self._sus(pop, fit)
        else:  # default: roulette
            return self._roulette(pop, fit)

    # ── genetic operators ─────────────────────
    def crossover(self, a, b):
        """Single-point crossover."""
        if random.random() < self.crossover_rate:
            p = random.randint(1, self.bits - 1)
            return a[:p] + b[p:], b[:p] + a[p:]
        return a[:], b[:]

    def mutate(self, c):
        """Bit-flip mutation."""
        return [1 - bit if random.random() < self.mutation_rate else bit for bit in c]

    # ── main loop ─────────────────────────────
    def run(self) -> tuple[float, float, list[float]]:
        """
        Run the GA.

        Returns
        -------
        best_x   : x value at the best solution found
        best_f   : fitness at best_x
        history  : best fitness per generation
        """
        pop = self.create_population()
        best_x: float = 0.0
        best_f: float = -1e9
        best_chrom: list[int] = []
        history: list[float] = []

        for _ in range(self.generations):
            xs, fs = self.evaluate(pop)

            # Track global best
            gen_best_idx = max(range(len(fs)), key=lambda j: fs[j])
            if fs[gen_best_idx] > best_f:
                best_f = fs[gen_best_idx]
                best_x = xs[gen_best_idx]
                best_chrom = pop[gen_best_idx][:]

            history.append(best_f)

            # Build next generation
            new_pop: list[list[int]] = []

            # Elitism: carry the best individual unchanged
            if self.elitism:
                new_pop.append(best_chrom[:])

            while len(new_pop) < self.pop_size:
                p1 = self.select(pop, fs)
                p2 = self.select(pop, fs)
                c1, c2 = self.crossover(p1, p2)
                new_pop.append(self.mutate(c1))
                if len(new_pop) < self.pop_size:
                    new_pop.append(self.mutate(c2))

            pop = new_pop

        return best_x, best_f, history


# ──────────────────────────────────────────────
# Multi-run utility
# ──────────────────────────────────────────────
def multi_run(
    n_runs: int = 30,
    **ga_kwargs,
) -> dict:
    """
    Run the GA multiple times and collect statistics.

    Returns a dict with keys:
        best_x_list, best_f_list, histories,
        mean_f, std_f, best_f, worst_f
    """
    best_x_list: list[float] = []
    best_f_list: list[float] = []
    histories: list[list[float]] = []

    for i in range(n_runs):
        seed = ga_kwargs.pop("seed", None)
        ga = GeneticAlgorithm(seed=seed, **ga_kwargs)
        x, f, h = ga.run()
        best_x_list.append(x)
        best_f_list.append(f)
        histories.append(h)

    return {
        "best_x_list": best_x_list,
        "best_f_list": best_f_list,
        "histories": histories,
        "mean_f": statistics.mean(best_f_list),
        "std_f": statistics.stdev(best_f_list) if n_runs > 1 else 0.0,
        "best_f": max(best_f_list),
        "worst_f": min(best_f_list),
        "best_x": best_x_list[best_f_list.index(max(best_f_list))],
    }
