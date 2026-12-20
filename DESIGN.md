# qbmkit — design document

> The unifying, open-source library for **Quantum Boltzmann Machines (QBMs)**.
> Install name: `qbmkit`. Import name: `qbm`.

This document is the authoritative specification: the abstractions, the math
conventions, the public API, and the conventions every contributor must follow.
Code is written *against this document*, and the test suite enforces it.

---

## 1. Philosophy: one object, one primitive

Three independent architecture studies and a survey of the QBM literature all
collapse to the same two facts.

**One object — the parameterized Gibbs state.** Every QBM model in the
literature is a parameterized thermal state

```
rho(theta) = exp(-G(theta)) / Z(theta),   G(theta) = sum_j theta_j G_j,   Z = Tr exp(-G(theta))
```

optionally **wrapped by real-time evolution** `omega = e^{-iH(phi)} rho e^{+iH(phi)}`
(the *Evolved QBM*), and optionally **observed through a visible/hidden partial
trace** `rho_v = Tr_h rho`. A model is therefore nothing but:

- a list of Hermitian **generators** `G_j` (Pauli strings),
- which coefficients `theta_j` are free,
- (optionally) real-time generators `H_k` and parameters `phi_k`,
- (optionally) a visible/hidden partition.

Classical BM, fully-visible QBM, restricted/semi-quantum RBM, deep/semi-restricted,
and the Evolved QBM are all instances of this one class.

**One hard primitive — the belief-propagation channel.** Every gradient and
*every* quantum-Fisher-information metric in the papers is a thin algebraic
recombination of the **high-peak-tent / belief-propagation channel**

```
Phi_theta(X) = integral dt p(t) e^{-iG t} X e^{+iG t},   p(t) = (2/pi) ln|coth(pi t / 2)|
```

and its real-time companion `Psi_phi`. On the dense backend we never sample `t`:
in the eigenbasis of `G` the channel is **exact and diagonal in superoperator
form** (Section 4).

The design consequence: implement the Gibbs state and `Phi_theta` once, and
generative modeling, ground-state energy, state learning, SDP, free-energy
minimization, quantum natural gradient, and barren-plateau diagnostics all
follow as combinations of the same primitives.

---

## 2. Layered architecture

```
facade            qbm.learn(...) / qbm.fit(...)          <- 5-line beginner surface
tasks             generative / ground_state / state_learning / sdp / barren_plateau
primitives        models | losses | metrics (QFI) | optimizers
core              ParamHamiltonian, ThermalState, Phi_theta   <- the unifying substrate
backend seam      Backend Protocol  (dense | tensor-network | circuit/hardware | pauli-propagation)
```

Rules:

- **Only the backend layer touches concrete linear algebra / hardware.** Losses,
  metrics, optimizers, models, and tasks are written against the `Backend`
  Protocol and the `ThermalState` handle — never against NumPy directly (one
  pragmatic exception: parameter vectors are plain NumPy arrays).
- **Everything pluggable is registered.** A new model/loss/metric/optimizer/
  backend is a small class registered by decorator; the core is never edited.
- **The facade and the explicit API are the same objects underneath.** The
  beginner one-liner just wires sensible defaults.

---

## 3. Conventions

- **Units / temperature.** Inverse temperature `beta` is absorbed into `theta`
  (equivalently `beta = 1`). A scalar `beta` may multiply `G` where convenient
  (e.g. sample-based backends), but the analytic default folds it in.
- **Generators** `G_j` are Hermitian; in v1 they are dense matrices built from
  Pauli strings. `G(theta) = sum_j theta_j G_j`.
- **Model vs target.** `G(theta)` defines the *state*. The *target* of a task is
  separate: an observable Hamiltonian `H` (energy), a classical distribution `q`
  (generative), or a density matrix `sigma` (state learning). They are distinct
  objects and never conflated.
- **Hilbert-space order.** Qubit 0 is the leftmost tensor factor: `pauli("XIZ")`
  is `X ⊗ I ⊗ Z`. Computational-basis index `v` has qubit 0 as the most
  significant bit.
- **Gradients are real vectors** indexed by the free parameters, same length and
  order as `theta`.

---

## 4. The core math (the contract the code implements)

Let `G(theta) = V diag(w) V^dag` be the eigendecomposition, `w0 = min(w)`, and

```
p_k = exp(-(w_k - w0)) / Ztilde,   Ztilde = sum_k exp(-(w_k - w0)),   log Z = -w0 + log Ztilde
rho = V diag(p) V^dag
<O> = Tr(rho O) = sum_k p_k (V^dag O V)_{kk}
```

**Why eigendecomposition, not `expm(-G)/Z`.** `expm(-G)` overflows whenever `G`
has a sufficiently negative eigenvalue; the shift `exp(-(w - w0))` is
overflow-immune. One `eigh(G)` also yields `ln rho`, `sqrt(rho)`, `log Z`, the
channel `Phi`, and all three metrics — `expm` gives only `rho`. This supersedes
the dense `expm` pattern used in earlier QBM code.

**Belief-propagation channel (eigenbasis, exact).** With `Delta = w_k - w_l`,

```
Phi(X)_{kl} = X_{kl} * phi(Delta),   phi(Delta) = (2/Delta) tanh(Delta/2),   phi(0) = 1
```

`phi` is the Fourier transform of the high-peak-tent density `p(t)` — so the dense
backend evaluates `Phi` exactly with no time sampling. (Circuit/TN backends
realize the *same* `Phi` via Monte-Carlo sampling of `t ~ p(t)`.)

**State derivative (the shared kernel).** In the eigenbasis,

```
(d_j rho)_{kl} = (G_j)_{kl} * K_{kl} + delta_{kl} * p_k * <G_j>
K_{kl} = (p_k - p_l) / (w_k - w_l)   for k != l,    K_{kk} = -p_k
```

This `d_j rho` is the single object every gradient and every metric is built
from. (Check: `Tr(d_j rho) = 0`.)

**Gradients.**

- *Energy / observable* `L = Tr(O rho)`:  `d_j L = Tr(O * d_j rho)`.
- *Relative entropy* `L = D(sigma || rho) = Tr(sigma ln sigma) - Tr(sigma ln rho)`:
  `d_j L = <G_j>_sigma - <G_j>_rho` (data minus model — the classic
  positive/negative phase). Exact for the fully-visible case even when the `G_j`
  do not commute, because `sigma` is fixed. Negative log-likelihood of a
  classical distribution `q` is the special case `sigma = diag(q)`.
- *Free energy* `F = <H> - T S`: at the exact Gibbs state, `d_j F = <H_j>` by the
  Gibbs variational identity.
- *Hidden-unit* models: with a **diagonal visible register** the exact likelihood
  gradient is `d_j L = sum_v q(v) <G_j>_{sigma_v} - <G_j>_rho`, where
  `sigma_v = |v><v| (x) rho_v` uses the *exact conditional* hidden Gibbs state
  `rho_v = e^{-G_h(v)}/Z_v` (the **Gibbs map**, `qbm.gibbs_map`). Since
  `d_theta Tr[e^{-G}] = -Tr[(d_theta G) e^{-G}]` holds even for non-commuting `G`,
  this is exact for non-commuting hidden operators — and it needs only
  `generator_expectations()`, so it works on every backend. The dense
  Frechet-derivative route (`MarginalNLL`, via `d_j rho`) remains available and the
  two agree to ~1e-16. For a *non*-diagonal visible register only the dense route
  applies.

**Quantum Fisher / information metrics (one formula, three kernels).** Every
monotone metric is

```
g^c_{ij} = sum_{kl} W^c_{kl} * Re( (d_i rho)_{kl} * conj((d_j rho)_{kl}) )
```

with the Morozova–Chentsov weight `W^c_{kl} = 1 / c(p_k, p_l)`:

| metric            | mean `c(x,y)`                 | weight `W = 1/c`              |
|-------------------|-------------------------------|-------------------------------|
| Fisher–Bures (SLD)| arithmetic `(x+y)/2`          | `2 / (x+y)`                   |
| Kubo–Mori (BKM)   | logarithmic `(x-y)/(ln x-ln y)`| `(ln x - ln y)/(x - y)`      |
| Wigner–Yanase     | `((sqrt x + sqrt y)/2)^2`     | `4 / (sqrt x + sqrt y)^2`     |

**Arbitrary metrics.** Because the metric enters *only* through `W`, the library is not
limited to those three. The **alpha-z information matrices** of arXiv:2510.02218
(Wilde), derived from the alpha-z Renyi relative entropies, are the kernel (Thm 10)

```
zeta(x,y) = z/(a(1-a)) * (x^((1-a)/z) - y^((1-a)/z))/(x-y)
                       * (x^(a/z) - y^(a/z))/(x^(1/z) - y^(1/z)),   zeta(x,x) = 1/x
```

and the three metrics above are special cases: Kubo-Mori is `a -> 1` (any `z`),
Fisher-Bures is `(a,z) = (1/2, 1/2)`, Wigner-Yanase is `(1/2, 1)`. `z = 1` gives the
Petz-Renyi family and `z = a` the sandwiched-Renyi family. `CustomMetric` takes any
user kernel. `alpha_z_is_monotone` implements the data-processing region (Fact 9 of
the paper); outside it the matrix is still defined but is not a monotone metric, and
`AlphaZ` warns.

These satisfy the Loewner orderings `g_FB <= g_WY <= 2 g_FB` and `g_KM >= g_FB`,
which the test suite asserts. **Kubo–Mori is the default QBM metric** (it is the
Hessian of the free energy, giving Newton-like natural-gradient steps for Gibbs
states); SLD/Fisher–Bures is the right choice for pure-state / circuit ansätze.

**Optimizers.**

- Gradient descent / Adam: `theta <- theta - eta * grad`.
- Quantum natural gradient: `theta <- theta - eta * (g + lambda I)^{-1} grad`,
  with ridge `lambda` (paper prefactors such as 4·eta for FB and 2·eta for KM are
  absorbed into `eta`).
- Newton (free-energy Hessian = Kubo–Mori) is a natural-gradient special case.

---

## 5. Backend Protocol (the swap seam)

A backend turns a `ParamHamiltonian` + parameters into a `ThermalState` handle
and answers a small set of questions in the *language of QBM math*, so dense,
tensor-network, and circuit backends can all satisfy it:

```python
class Backend(Protocol):
    def thermal_state(self, ham: ParamHamiltonian, theta: np.ndarray) -> ThermalState: ...

class ThermalState(Protocol):
    def expect(self, op) -> float: ...                 # <O>
    def grad_rho(self, generators) -> list: ...        # [d_j rho]  (eigenbasis-aware)
    def belief_prop(self, op): ...                     # Phi(op)
    def log_partition(self) -> float: ...              # log Z
    def density_matrix(self): ...                      # rho (dense form, for small n)
    def sample(self, n: int) -> np.ndarray: ...        # computational-basis bitstrings
    # plus eigendata (w, V, p) for analytic losses/metrics
```

v1 ships `DenseBackend` (NumPy/SciPy `eigh`). `TensorNetworkBackend` (quimb) and
`CircuitBackend` (PennyLane/Qiskit; statevector / density-matrix / hardware) are
added later as new implementations of the same Protocol — **zero changes to user
code or to the layers above**. A `verify_backends_agree` test harness asserts
gradients/metrics match across backends on small systems.

---

## 6. Public API

### Task layer — one call per research question

Every task is a thin recipe over the same core and returns a `Result`
(`.model`, `.history`, `.report()`, plus task-specific fields):

```python
qbm.learn(data)                  # generative modelling      -> .kl, .history
qbm.ground_state(H)              # ground-state energy       -> .energy, .exact_energy, .error
qbm.learn_state(sigma)           # quantum-state learning    -> .relative_entropy
qbm.free_energy_min(H, T)        # free energy / Gibbs prep  -> .free_energy, .error
qbm.solve_sdp(C, A, b)           # semidefinite programming  -> .X, .objective, .y
```

Everything is registry-addressable, so components are plugins, not forks:

```python
qbm.available()                       # {'model': [...], 'loss': [...], ...}
qbm.build("optimizer", "adam", lr=0.1)

@qbm.register("loss", "my_loss")
class MyLoss(qbm.losses.Loss): ...
```

### Explicit API

```python
import qbm

# --- beginner: learn a classical distribution in a few lines ---
data  = qbm.datasets.bars_and_stripes(grid=3)      # probability vector over 2^9
model = qbm.learn(data)                             # defaults: FullyVisibleQBM + rel-entropy + Adam + dense
print(model.kl(data))
samples = model.sample(1000)

# --- researcher: ground-state energy via quantum natural gradient (Kubo-Mori) ---
H = qbm.hamiltonians.tfim(n=6, J=1.0, g=1.5)
model = qbm.FullyVisibleQBM(n=6)                    # default local generators {Z_i, X_i, Z_iZ_{i+1}}
hist = qbm.fit(model,
               loss=qbm.losses.Energy(H),
               optimizer=qbm.optim.NaturalGradient(metric="kubo_mori", lr=0.05),
               steps=300)
print("E_est =", model.energy(H), " E0 =", qbm.oracles.ground_energy(H))

# --- researcher: learn a target quantum state ---
sigma = qbm.oracles.gibbs(qbm.hamiltonians.heisenberg(n=5), beta=1.0)
model = qbm.FullyVisibleQBM(n=5)
qbm.fit(model, loss=qbm.losses.RelativeEntropy(sigma), optimizer=qbm.optim.Adam(lr=0.05), steps=300)
```

---

## 7. Repository layout

```
src/qbm/
  operators.py        # pauli, generator sets (pauli_pool, rbm_generators), ParamHamiltonian
  channels.py         # belief-propagation multiplier phi(Delta), kernels
  backends/
    base.py           # Backend + ThermalState Protocols
    dense.py          # DenseBackend, DenseThermalState (eigh)
  models/
    base.py           # Model ABC
    fully_visible.py  # FullyVisibleQBM
  losses/
    base.py · energy.py · relative_entropy.py
  metrics/
    base.py · monotone.py   # KuboMori / FisherBures / WignerYanase (one kernel)
  optim/
    base.py · gradient.py   # GD, Adam · natural_gradient.py
  train/loop.py         # fit(), History
  data/
    datasets.py · hamiltonians.py · oracles.py
  registry.py · facade.py · __init__.py
examples/   tests/   README.md   DESIGN.md   pyproject.toml
```

---

## 8. Correctness is a feature

A *reference* library must be trustworthy. The dense eigendecomposition backend is
an exact oracle, and the suite (100+ tests) gates every change across seven tiers:

1. **Exact / closed form** — eigendecomposition Gibbs state vs `expm`; sqRBM
   closed form vs dense Gibbs; commuting limit = classical Boltzmann machine;
   free energy = `-log Z`; unconstrained SDP = `exp(beta C)/Z`.
2. **Internal identities** — analytic gradient vs finite differences (every loss);
   analytic vs JAX autodiff (~1e-15); metric Loewner orderings
   `g_FB <= g_WY <= 2 g_FB`, `g_KM >= g_FB`; `g_KM = Hessian(log Z)`; variational
   bounds `F >= F_exact`, energy `>= E0`; SDP strong duality and KKT.
3. **Cross-backend** — dense, statevector (TFD) and jax agree to ~1e-9 on states,
   expectations, gradients and metrics.
4. **Convergence** — realizable targets reach machine precision; ground energy vs
   exact diagonalisation; SDP vs an independent scipy-BFGS reference solver.
5. **Paper reproductions** (`tests/reproductions/`) — sqRBM expressivity
   (2502.17562), QNG vs GD (2410.24058), EQBM expressivity (2501.03367),
   barren-plateau-free QBM training (2410.12935).
6. **Property-based** (`tests/test_properties.py`, Hypothesis) — random
   Hamiltonians: valid states, PSD/ordered metrics, correct gradients, cross-backend
   agreement, TFD identities.
7. **Scaling benchmarks** (`benchmarks/scaling.py`) — time/memory vs qubit count
   with the empirical scaling exponent and the documented dense ceiling.

---

## 9. Roadmap

- **v0.1 (done)** — dense+analytic core; `FullyVisibleQBM`; relative-entropy /
  energy losses; GD/Adam + natural gradient; KM/FB/WY metrics; the three
  thin-slice tasks (generative, ground-state, state learning) end-to-end with
  oracle tests.
- **v0.2 (done)** — `FreeEnergy` loss; barren-plateau / gradient-variance
  diagnostics; visible + hidden units (`VisibleHiddenQBM`) with the **exact**
  marginal-likelihood gradient (`MarginalNLL` via the `diagonal_gradient`
  primitive); four guided teaching notebooks; registry scaffolding.
- **v0.3 (done)** — semi-quantum RBM (`SemiQuantumRBM`) with the closed-form
  cosh/tanh fast path and analytic gradients (arXiv:2502.17562), cross-validated
  against the exact dense Gibbs marginal; exact relative-entropy gradient to a
  *quantum* target with hidden units (`MarginalRelativeEntropy`) via the Fréchet
  derivative of `log` — the dense-exact counterpart of the modular-flow lift
  (arXiv:2512.19819); a fifth teaching notebook on expressivity.
- **v0.4 (done)** — Evolved QBM (`EvolvedQBM`): `omega = e^{-iH(phi)} rho(theta) e^{+iH(phi)}`
  with exact `theta` and `phi` gradients (Daleckii–Krein kernel for `d_phi U`) and
  the full `(theta, phi)` quantum Fisher information (all three variants) — all
  reusing the existing `Energy` / `MarginalRelativeEntropy` losses and metric
  machinery via the generic `{d_i omega}` interface. Sixth teaching notebook.
- **v0.5 (done)** — three backends behind one seam + registry
  (`get_backend`/`register_backend`/`available_backends`):
  - `dense` (default), `statevector` (thermofield-double purification, exact ==
    dense, optional **shot noise** for sample-complexity), and `jax`
    (autodiff-powered: gradients via `jax.grad`, QFI metrics via `jax.jacrev`,
    GPU-capable, optional extra). `qbm.purification` (TFD statevector, reduced
    state, entanglement entropy = thermal entropy) and `qbm.autodiff` (differentiate
    novel density-matrix losses) ship alongside.
  - The JAX backend reproduces the analytic engine to ~1e-15, **independently
    validating** the belief-propagation gradient and all three QFI formulas via
    automatic differentiation. Cross-backend agreement is in the test suite; two
    teaching notebooks (07, 08).
- **v0.6 (done)** — the **task layer** (`qbm.ground_state`, `learn_state`,
  `free_energy_min`, `solve_sdp` alongside `learn`), each returning a `Result`;
  **SDP solving** through entropy-regularised duality (`losses/sdp.py`), where the
  dual's stationary point *is* a QBM thermal state and natural gradient with
  `lr = beta` is exactly Newton's method; `ParamHamiltonian.offset`;
  `operators.pauli_pool` (complete k-local generator sets); the **registry wired to
  every built-in** (`qbm.register` / `build` / `available`); CI on Python 3.9–3.13
  with lint, format and notebook-execution gates; `CONTRIBUTING.md`, `CITATION.cff`,
  pre-commit and issue templates.
- **v0.7 (done)** — the verification suite (Phase 3): four paper reproductions
  (`tests/reproductions/`), Hypothesis property-based tests, a scaling benchmark,
  and an examples gallery. 100+ tests; CI green on Python 3.9–3.13 × {core, jax} ×
  {Linux, macOS}.
- **v0.8 (done)** — scaling (Phase 4): a **tensor-network backend** (quimb) that
  represents the thermal state as a purified MPS and reaches 20 qubits in ~1 s at
  bond dimension 4 (a dense `rho` would be ~17 TB), validated against the dense
  engine to ~1e-6; **sample-based training** (`qbm.sampling`) with block-Gibbs
  chains and contrastive divergence, exact for commuting hidden units and a
  documented approximation otherwise; and the lazy-generator fix below.
- **v0.9 (done)** — the **circuit backend**: a vendor-neutral circuit IR with its own
  statevector simulator, TFD state synthesis, Hadamard-test estimators for the energy
  gradient and the α-z information matrices, and Qiskit / PennyLane / OpenQASM 3 as
  thin *emitters*. No SDK is imported by the core — enforced by tests.
- **v0.10 (done)** — **VarQITE** variational Gibbs preparation
  (`qbm.circuits.varqite`, `gibbs_prep="varqite"`): McLachlan's variational principle
  on the thermofield double, driven from expectation values only and emitted as
  gate-level circuits that export to OpenQASM 3. Includes the *tilt-partner*
  construction (exact for commuting Hamiltonians), the measured (Hadamard-test) route
  for `A` and `C` validated against the exact route to ~1e-15, and the McLachlan
  **residual** as a hardware-computable error diagnostic.
- **v0.10.1 (done)** — **end-to-end training on variationally prepared states**:
  `qbm.learn(..., backend=CircuitBackend(gibbs_prep="varqite"))` rebuilds `rho(theta)`
  with VarQITE at every optimisation step. `fit` gained `monitor=` (a measurable
  training curve, since the relative-entropy *value* needs `log Z` and is refused —
  recorded as `nan` — while its *gradient* is pure expectation values) and `stop=`
  (halt on any measurable condition, e.g. the McLachlan residual).
- **v0.11 (done)** — **Pauli-propagation backend** (`qbm.pauli_prop`,
  `backend="pauli_propagation"`): the thermal state as a sparse sum of Pauli strings
  evolved under imaginary time (arXiv:2602.04878), with the imaginary-time gate branching
  on *commutation* (`P → cosh 2θ P − sinh 2θ PG` for commuting terms), small-coefficient /
  Pauli-weight truncation, and the locally normalised chain-rule **sampler** of *Sampling
  from Thermal Quantum States via Pauli Propagation* — valid samples with exact
  likelihoods from a truncated, possibly non-physical state. Exact for commuting
  Hamiltonians, first-order-Trotter otherwise, topology-agnostic; pure NumPy. A QBM trains
  through the unchanged `qbm.learn` API (relative-entropy gradient = generator
  differences, read off the Pauli coefficients). Same expectation-based scope as the TN /
  circuit backends: metrics, energy gradient, `log Z` and entropy raise a clear error.
- **v0.12 (done)** — the **Gibbs map** (`qbm.gibbs_map`, `qbm.losses.GibbsMapNLL`).
  With a diagonal visible register `G(theta) = (+)_v G_h(v)`, so the hidden register is
  traced out *exactly* rather than sampled. This (a) removes the non-commuting
  contrastive-divergence bias — the sampler now sits at the finite-sample floor
  (TVD 0.003 vs 0.26 for the block-Gibbs chain) — and (b) makes the exact likelihood
  gradient `sum_v q(v) <G_j>_{sigma_v} - <G_j>_rho` depend only on
  `generator_expectations()`, so **hidden-unit training runs on the tensor-network,
  circuit and Pauli-propagation backends** (matches the dense Frechet route to 4e-16).
  The map also supplies `log Z`, so the loss *value* survives on those backends too.
- **v0.13 (done)** — **one description of every generator set**:
  `pauli_pool` places Pauli words on a coupling graph (`"all"`, `"chain"`, `"ring"`,
  `"grid"`, `"star"`, or an explicit edge list), and `rbm_generators` covers the
  classical, semi-quantum and fully quantum restricted machines by the choice of
  `visible_paulis` / `hidden_paulis`. `local_pauli_generators` is gone. **Dense-free
  training path**: `RelativeEntropy` reads target moments from the Pauli labels and
  accepts a probability vector, so `qbm.learn` on the tensor-network backend trains a
  20-qubit model. `learn_state` with hidden units now uses a fully quantum RBM.
  **Pauli propagation truncates after every gate**, as the reference implementation
  does, so its cost follows the strings it retains and it runs past the dense ceiling;
  a truncated state's distribution is its sampler's. VarQITE guards report the best
  state that passed. Released as 0.13.0; see `CHANGELOG.md`.
- **v0.14+ (next)** — Petz–Tsallis loss; metrology / Cramér–Rao module; a vectorised
  Pauli-propagation kernel; a cross-backend benchmark; docs site.

**Generator-set note (v0.13).** There used to be two builders for one register:
`local_pauli_generators` (chosen fields and couplings on a chain or all pairs) and
`pauli_pool` (every Pauli up to a locality, on all pairs). Neither contained the other —
the first could not go beyond two-body terms, the second could not restrict the graph or
the operators — and the same nearest-neighbour list was hand-written a third time in the
tensor-network tests. Both are the same object, *words on a graph*, so there is now one
function with two ways to name the words: explicit `terms`, or `locality`/`paulis` for
all of them. A `k`-letter word is placed on every connected set of `k` sites, which
reduces to "every site" for fields, "every edge" for couplings and "every `k`-subset" on
the complete graph. Generators are ordered word by word. Two silent failures went with
the old code: a periodic chain on two sites returned `ZZ` twice (a singular metric), and
`periodic=True` was ignored for all-to-all coupling; the first is now impossible and the
second an error. Migration: `local_pauli_generators(n, fields=F, couplings=C,
connectivity=c)` becomes `pauli_pool(n, terms=(*F, *C), connectivity=c)` with
`connectivity="chain"` spelled out (the pool's default graph is `"all"`),
`FullyVisibleQBM(fields=F, couplings=C)` becomes `FullyVisibleQBM(terms=(*F, *C))`, and
`pauli_pool(n, 3)` becomes `pauli_pool(n, locality=3)`.

The restricted machines follow the same rule. `rbm_generators` was hard-wired to `Z` on
the visible units; it now takes `visible_paulis` as well, and that one argument is the
whole difference between a semi-quantum and a fully quantum RBM. The default stays
diagonal because classical data needs it — `G = ⊕_v G_h(v)` is what the closed-form
marginal and the Gibbs map rest on — but a diagonal visible register also means a
diagonal visible *state*, so a quantum target cannot be reached: `learn_state(sigma,
n_hidden=1)` used to stall at exactly `D(sigma || diag(sigma))` (0.5517 for a two-qubit
TFIM Gibbs state) and now reaches 1e-9.

**Scaling note (v0.13).** The v0.8 note below ends with "any future backend that scales
must avoid touching `.generators`" — but so must everything else on the training path,
and two things did not. `RelativeEntropy` computed `Tr(sigma G_j)` from the dense
generators (and its `value` built `G(theta)` as a matrix before asking for `log Z`), and
`qbm.learn` passed the data as `diag(q)`. Either one re-imposed the `4^n` ceiling on a
tensor-network run. Now the target moments come from the labels — a Pauli string has one
nonzero per column, so `Tr(sigma P)` is a sum over `2^n` entries, and for a classical
target one Walsh–Hadamard transform of `q` yields every `Z`-string moment — the loss
accepts `q` itself, and `value` asks for `log Z` first. The same transform replaced the
`2^n x n_terms` table behind the Pauli-propagation `probabilities()`. A test replaces
`ParamHamiltonian.generators` with a tripwire and trains through it. What remains is each
backend's own cost, and the Pauli-propagation engine turned out to have a leak of its
own there (next note).

**Truncation note (v0.13).** The Pauli-propagation engine used to truncate once per
Trotter *layer*. Between two truncations the sum then grew through every gate of the
layer, so the working set bore no relation to the result: on a 10-qubit chain
(`coeff_cutoff=1e-3`, `max_weight=3`) it held 184k strings in order to return 727, took
18 s, and 12 qubits did not finish. That contradicted the claim the backend is built on —
cost set by the retained strings — and it was a deviation from the reference
`PauliSampling.jl`, whose `applymergetruncate_ite!` truncates after every gate. The engine
now does the same: a string above the weight cap is never created, and coefficients below
the cutoff are dropped after each gate. A gate can at most double the sum, so the peak
is within a factor of two of what the truncation lets through (574 strings held to return
457 on that chain, in 0.08 s; 20 qubits in half a second). `PauliSum.peak_terms` reports
the working set so that this is checked, not assumed.

Two consequences are worth knowing. First, per-gate truncation is harsher at the same
nominal cutoff: contributions to a string that used to add up inside a layer before
being judged are now judged one at a time. Where the cutoff sits well below the size at
which a gate brings a string in, `tanh(|theta_k|/L)`, nothing changes to three digits
(the truncation study of notebook 13 trains to KL 6.86e-3 at `1e-3` against 6.66e-3
before, and the same to 0.2% at `1e-4` and below); near or above it, fewer strings survive —
and since that size shrinks as `1/L`, the cutoff has to come down when the number of
layers goes up. Second, a state truncated that hard is not positive, and its diagonal is
not a distribution. The notebook used to read a KL off that diagonal after clipping it,
which turned any negative entry into a number in the tens (the weight-truncation curve
it showed, at 38, 33 and 4.8, was this artefact). It now scores a truncated model by the
distribution it actually samples from, through the sampler's exact likelihoods, which is
a divergence at any truncation level and coincides with the diagonal one whenever the
state is positive.

**Distribution note (v0.13).** That raised a question the library had left open: if a
truncated Pauli sum's diagonal is not a distribution, which distribution does the model
have? It is the one its locally normalised sampler draws from, and
`PauliPropThermalState.probabilities()` now returns it — computed for all `2^n`
outcomes at once from the prefix quasi-marginals, in `O(n 2^n)` like the diagonal
itself, and equal to `diag(rho)` whenever that is non-negative. It is what `sample()`
draws and what `log_likelihood()` scores, so the state is consistent with itself; before,
`probabilities()` was the diagonal while `sample()` drew from the sampler. Everything
built on `probabilities()` — `Model.kl`, the KL monitor of `qbm.learn`, hidden-unit
marginals — is therefore a genuine divergence or distribution at any truncation. On the
5-qubit run at cutoff `1e-2` the monitor had read a clipped diagonal and reported 10 to
35 where the model's divergence was 0.2 to 0.5. The raw quasi-diagonal remains
`pauli_sum().probabilities()`, and the `ThermalState` protocol now defines
`probabilities()` as the distribution `sample()` draws from, which is `diag(rho)` for
every other backend.

**Hidden-unit note (v0.12).** Before this, `MarginalNLL` was the only exact route and it
needs `d_j rho` (`diagonal_gradient`), which capped hidden units at the dense ceiling —
the tensor-network backend did not even refuse it cleanly (bare `AttributeError`, now a
`NotImplementedError` naming the alternative). The Gibbs map is the general fix, and it
costs `O(D_distinct * 8^n_hidden)`: independent of the number of *visible* units, so the
hidden count is the only exponential left. `qbm.sampling` is kept as the cheaper, purely
local option that needs no `2^n_hidden` eigendecomposition and is exact for classical RBMs.

**Pauli-propagation note (v0.11).** This is the library's third *classical* engine, and
it occupies a genuinely different corner from the dense and tensor-network backends: cost
is set by the number of retained Pauli strings, so it is cheap at high temperature and for
near-classical (mostly commuting) Hamiltonians and, unlike an MPS, indifferent to
connectivity. Its natural output is *samples*, which is why the sampling paper pairs it
with QBM generative modelling. The shipped engine is dependency-free NumPy chosen for
clarity and exact validation; the many-qubit, GPU/multi-thread implementation of the
papers is `PauliPropagation.jl`. It reuses the `monitor=` / `nan`-loss machinery from
v0.10.1 verbatim — the relative-entropy value again needs `log Z` (unavailable from a
truncated Pauli sum) while its gradient does not.

**Training note (v0.10.1).** Device-native training exposes an asymmetry worth stating
plainly: **the gradient is measurable but the loss value often is not.** The generative
gradient is `<G_j>_data - <G_j>_model`; its relative-entropy value needs `log Z`. So
`fit` records `nan` for a refused value, keeps descending, and reports a measurable
`monitor` instead. The second lesson is that an approximate state feeds back into its
own optimisation: ground-state objectives drive `beta -> infinity`, degrading the
preparation until the gradient it produces destabilises the run. The McLachlan residual
climbs with that degradation and jumps when the run collapses, so `stop=` on it halts the
run. It is not a reliable *early* warning, though, and this note used to say it was. On
the developer's machine a threshold of 0.05 is crossed four steps before the collapse,
and 0.1 on the collapsing step; on Python 3.13 CI the same run crosses 0.05 only once it
has collapsed, with the energy already off by 1.0. So the state a guard flags is never
the answer: the best state that passed it is. `fit`'s docstring, example 08, notebook 12
and `test_ground_state_training_is_guarded_by_the_residual` all say so (v0.13).

**Preparation note (v0.10).** The circuit backend now has two Gibbs-preparation
strategies and they answer different questions. `"exact"` synthesises the TFD
amplitudes from `eigh(G)` into one opaque `unitary`; it is *not* a quantum algorithm,
but it isolates estimator error from preparation error, which is what the α-z /
gradient tests need. `"varqite"` is the algorithm: only expectation values, only gates.
Neither subsumes the other, so both ship, and `resource_estimate()` reports the
`O(L^2)`-circuits-per-time-step cost of the variational route up front.

**Scaling note (v0.8).** `ParamHamiltonian` materialises Pauli generators
**lazily**. Building them eagerly costs `n_params * 4^n` complex entries, which caps
*every* backend at ~13 qubits no matter how it represents the state; the
tensor-network backend works from the Pauli labels and so never pays that cost.
Any future backend that scales must likewise avoid touching `.generators`.

**Design note (the unification, validated through v0.4).** Every model exposes a
small generic interface — `density_matrix()`, `expect(O)`, `observable_gradient(O)`,
`state_derivatives()` (`{d_i rho}` in the computational basis), `metric(kind)`,
`diagonal_gradient()`. Losses and metrics are written against *that* interface, so
each new model (fully-visible, visible+hidden, sqRBM, Evolved) reuses the existing
`Energy`, `RelativeEntropy`/`MarginalRelativeEntropy`, NLL, free-energy losses, the
three QFI metrics, and every optimizer with little or no new loss/metric code. The
EQBM in particular added a model only — no new losses or metrics.

**Note on the hidden-unit gradient.** v0.2 implements the exact gradient of the
*measured-distribution* marginal likelihood `p(v) = Tr[(|v><v| (x) I) rho_vh]` by
differentiating the joint Gibbs state and projecting — no Golden–Thompson bound or
modular-flow lift required. The modular-flow lift (arXiv:2512.19819) is still
needed for relative-entropy training to a *quantum* target with hidden units, and
is scheduled for v0.3.
```
