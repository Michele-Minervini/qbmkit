# Changelog

All notable changes to `qbmkit`. Before 1.0 a minor version may change the public API;
such changes are listed under **Breaking**, each with a migration line. The design history behind each version is in the
roadmap and notes of [`DESIGN.md`](https://github.com/Michele-Minervini/qbmkit/blob/main/DESIGN.md).

## 0.13.0 — 2026-12-20

### Breaking

- **One builder for single-register generator sets.** `local_pauli_generators` is removed:
  `pauli_pool` now places Pauli words on a coupling graph and covers both former uses.
  - `local_pauli_generators(n, fields=F, couplings=C, connectivity=c)` becomes
    `pauli_pool(n, terms=(*F, *C), connectivity=c)`. The pool's default graph is `"all"`,
    so a chain must be asked for (`connectivity="chain"`). Generator order is unchanged
    for these calls.
  - `pauli_pool(n, 3)` becomes `pauli_pool(n, locality=3)`. The complete pool is now
    ordered word by word rather than site by site.
  - `FullyVisibleQBM(fields=F, couplings=C)` becomes `FullyVisibleQBM(terms=(*F, *C))`.
- **`periodic=True` is an error where it has no meaning** (`"all"`, `"star"`, an explicit
  edge list). It used to be ignored for all-to-all coupling.
- **`learn_state(sigma, n_hidden>0)` uses a fully quantum RBM** (X, Y, Z on both
  registers). The semi-quantum default had a diagonal visible state, so it could not
  learn a target with coherences: on a two-qubit TFIM Gibbs state it stalled at
  D(sigma || diag(sigma)) = 0.55, where the new default reaches 1e-9.
- **Pauli propagation truncates after every gate**, as the reference implementation
  does, instead of once per Trotter layer. Results of truncated runs change; at the same
  nominal cutoff the new rule keeps fewer strings. Keep `coeff_cutoff` well below
  `|theta| / trotter_steps`, the relative size at which a gate brings a string in.
- **A Pauli-propagation state's `probabilities()` is its sampler's distribution**, the one
  `sample()` draws from and `log_likelihood()` scores. It equals `diag(rho)` whenever that
  is non-negative; the raw quasi-diagonal is `state.pauli_sum().probabilities()`. The
  `ThermalState` protocol now defines `probabilities()` as the distribution `sample()`
  draws from.
- **The tensor-network backend's `probabilities()` raises `NotImplementedError` beyond 14
  qubits** (it used to fail with a `ValueError` from `density_matrix()`).

### Added

- **Coupling graphs** for every generator set: `"chain"`, `"ring"`, `"grid"`
  (`shape=(rows, cols)`, a torus with `periodic=True`), `"star"`, `"all"`, or an explicit
  list of edges. A `k`-letter word is placed on every connected set of `k` qubits. The
  same `connectivity` reaches `FullyVisibleQBM`, `qbm.learn`, `qbm.ground_state`,
  `qbm.free_energy_min` and the VarQITE ansatz.
- **`rbm_generators(..., visible_paulis=...)`** and **`VisibleHiddenQBM(visible_paulis=...)`**:
  classical, semi-quantum and fully quantum restricted machines from one builder.
- **Training without dense matrices.** `RelativeEntropy` reads target moments from the
  Pauli labels and accepts a probability vector, and `qbm.learn` no longer builds
  `diag(q)`. `qbm.learn` on the tensor-network backend recovers the 59 parameters of a
  20-qubit Ising chain to 2e-3; on the Pauli-propagation backend it trains at 16 qubits.
  `ParamHamiltonian.pauli_labels` tells a backend or loss when this route applies.
- **Pauli-propagation diagnostics:** `peak_terms` (the most strings held during the
  propagation, also in `resource_estimate()`), `PauliSum.sampler_probabilities()` (the
  sampler's distribution over all outcomes in O(n 2^n)), and computational-basis
  probabilities by a fast Walsh-Hadamard transform.
- Examples 06 and 09 end by training a 16-qubit model, on the tensor-network and the
  Pauli-propagation backend respectively.
- `CHANGELOG.md`, a Zenodo concept DOI with `CITATION.cff` and a How-to-cite section, a
  code of conduct, a JOSS paper draft (`paper/`), and a 24-week guided tour of the
  codebase (`docs/codebase-tour.md`).

### Fixed

- A periodic chain on two qubits produced the `ZZ` generator twice, which made every
  information metric singular.
- `RelativeEntropy.value` built `G(theta)` as a dense matrix before asking the backend
  for `log Z`, and its gradient read the dense generators, so training on a label-based
  backend was capped at the dense ceiling.
- The KL monitor of `qbm.learn` built a second thermal state every step, and on a
  truncated Pauli-propagation state it read a clipped diagonal, reporting values in the
  tens where the model's divergence was below one.
- Notebook 13's truncation study scored states with that clipped diagonal; it now uses
  the sampler's exact likelihoods.
- The VarQITE residual guard was reported by the state it halts on, which on some
  platforms has already collapsed. Example 08 and notebook 12 now report the best state
  that passed the guard, and `fit`'s docstring says which state `stop` leaves behind.

### Tests

423 tests, up from 292, including checks that the training path never touches dense
generators, that Pauli-propagation truncation bounds the working set, and that every
coupling graph gives exact gradients and a full-rank metric.

## Earlier versions

0.12.1 and before are described in the roadmap of
[`DESIGN.md`](https://github.com/Michele-Minervini/qbmkit/blob/main/DESIGN.md).
