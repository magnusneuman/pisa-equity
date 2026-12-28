"""Simulate the small dataset used by demo.py (demo_data.csv).

The file has the same columns as the parsed PISA file data/df2022.csv,
but every student is made up. There are four systems with 1,200 students
each, in 60 schools of 20 students:

  AAA  high performance, weak link between SES and score
  BBB  high performance, strong link between SES and score
  CCC  low performance, weak link between SES and score
  DDD  average performance; the link is stronger for girls than for boys

demo_data.csv is already in the repository. Run this script only to make
it again; the random seed is fixed.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N_SCHOOLS, N_PER_SCHOOL, N_PVS, N_REPS = 60, 20, 10, 80

# system: (mean score, points per unit of SES for girls, same for boys)
SYSTEMS = {
    "AAA": (540, 15, 15),
    "BBB": (520, 55, 55),
    "CCC": (370, 12, 12),
    "DDD": (460, 50, 20),
}


def hadamard_80() -> np.ndarray:
    """Hadamard matrix of order 80 (Paley construction, 79 is prime)."""
    q = 79
    squares = {(i * i) % q for i in range(1, q)}
    chi = np.array([0] + [1 if i in squares else -1 for i in range(1, q)])
    Q = chi[(np.arange(q)[:, None] - np.arange(q)[None, :]) % q]
    S = np.zeros((q + 1, q + 1), dtype=int)
    S[0, 1:], S[1:, 0], S[1:, 1:] = 1, -1, Q
    H = S + np.eye(q + 1, dtype=int)
    assert (H @ H.T == (q + 1) * np.eye(q + 1)).all()
    return H


def simulate_system(name: str, rng: np.random.Generator) -> pd.DataFrame:
    mean, slope_girls, slope_boys = SYSTEMS[name]
    n = N_SCHOOLS * N_PER_SCHOOL
    school = np.repeat(np.arange(N_SCHOOLS), N_PER_SCHOOL)
    gender = rng.integers(1, 3, n)                 # 1 = female, 2 = male
    ses = 0.4 * rng.normal(size=N_SCHOOLS)[school] + 0.9 * rng.normal(size=n)
    slope = np.where(gender == 1, slope_girls, slope_boys)
    ability = (mean + slope * ses + 20 * rng.normal(size=N_SCHOOLS)[school]
               + 65 * rng.normal(size=n))
    weight = rng.uniform(5, 15, N_SCHOOLS)[school]

    data = {"CNT": name, "ESCS": ses.round(4), "GENDER": gender,
            "W_FSTUWT": weight.round(4)}
    for p in range(1, N_PVS + 1):
        data[f"PV{p}MATH"] = (ability + 30 * rng.normal(size=n)).round(1)
    # Fay's method, factor 0.5: schools are paired; in each replicate one
    # school in the pair gets weight x 1.5 and the other weight x 0.5.
    sign = hadamard_80()[:, 1 + school // 2] * np.where(school % 2 == 0, 1, -1)
    for r in range(N_REPS):
        data[f"W_FSTURWT{r + 1}"] = (weight * (1 + 0.5 * sign[r])).round(4)
    return pd.DataFrame(data)


if __name__ == "__main__":
    rng = np.random.default_rng(2025)
    df = pd.concat([simulate_system(s, rng) for s in SYSTEMS])
    df.to_csv(os.path.join(HERE, "demo_data.csv"), index=False)
    print(f"wrote demo_data.csv: {len(df):,} simulated students")
