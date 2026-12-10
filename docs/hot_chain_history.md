# Hot-chain history: archive and (legacy) window

With `coldOnlyStorage` (non-RJ, `ensembleSize > 1`), only the cold chains go to the batch files. Differential
evolution (DE) and the GMM proposal still learn from each hot chain's own history, so the sampler has to decide
how much of that history to keep. There are two mechanisms:

- **Archive** (`hotChainArchiveSize > 0`, new): a thinned copy of the chain's *whole* sampling history.
- **Window** (`hotChainHistoryLength > 0`, the archive off; WINDOW-LEGACY): the chain's last N steps.

The window is scheduled for removal if the archive validates (see "Removing the window" below). Code that exists
only for the window carries the tag `WINDOW-LEGACY`, so `grep -rn WINDOW-LEGACY` finds it.

## Why the window is being replaced

With the window, each hot chain's DE and GMM proposals adapt to its last N steps for the whole run. That
adaptation never settles, and adaptive MCMC is only guaranteed to sample the target when the adaptation dies
away. In the EFPE injection tests (December 2026), the weight of the second `phiRef` mode came out:

| History | Mode-B weight (cold chains, after ~200 batches) |
|---|---|
| Full history (no window) | ~0.5 |
| Window 5000 | ~0.4, rising |
| Window 2000 | ~0.2 (one run stayed at 0.17 for 1200 batches) |

Taking the burn-in history out of the DE pool did not change the window-2000 result (a resumed run, which has
no burn-in data, stayed at ~0.2). The full history gives the right answer but its memory and per-batch cost grow
without bound.

## The archive

Each hot chain keeps every k-th step of its sampling history, counting steps from the start of sampling
(`rowsNotInMemory + row`). k starts at 1. When the archive reaches `hotChainArchiveSize` rows, k doubles and
every other row is dropped. So the archive:

- always holds between half and all of `hotChainArchiveSize` rows, spread evenly over the run;
- is exactly the set of steps `{0, k, 2k, ...}` below `archiveNextStep`;
- changes by a share of about `batch / steps so far` per batch, which goes to zero (diminishing adaptation);
- uses no random numbers, so it does not depend on batch boundaries or resumes.

Behaviour:

1. **Update:** `commitBatch` calls `updateHotArchive` after the batch file and before the checkpoint, so a
   checkpoint's archive covers every step the checkpoint counts. The archive is only updated during sampling.
2. **DE / block DE:** `bayesshipSampler::drawHistoryPair` draws both history points from the archive once it has
   `hotChainArchiveMinRows` rows (capped at half the archive size). The pool is therefore fixed during a batch.
   Before that (the first batch), and for cold chains, the previous rule applies: history in memory, plus the
   burn-in history during sampling.
3. **GMM:** fitted to the archive, and refitted only when the archive has changed (`archiveVersion`), i.e. once
   per batch.
4. **Memory:** with the archive on, `trimHotHistory` keeps only each hot chain's current position; the dropped
   steps go into the evidence offsets (`keepRecentHistory`), as with the window.
5. **Checkpoints:** `hotArchive.hdf5` (per chain: positions and their step numbers) plus `hotArchive` in
   `sampler.json` (size, and each chain's stride and next step). A resume restores the archive exactly; one with a
   different `hotChainArchiveSize` is refused. A checkpoint without an archive (e.g. from a window run) resumes
   with an empty archive and a NOTE.
6. **Cold chains:** unchanged (full history in memory, burn-in history in the DE pool).
7. **KDE proposal:** not adapted to the archive; with the archive on it only sees the current batch of a hot
   chain. GWAT does not use it.

Settings: `hotChainArchiveSize` (default 0 = off), `hotChainArchiveMinRows` (default 1000). In GWAT:
`MCMC_modification_struct::hotChainArchiveSize`; in the GWModel drivers: `hot_chain_archive_size` in
`sampler.yaml`.

Validation so far (toy model, 12-D, two modes): with the archive off the new build reproduces the old one
bit-for-bit; the archive satisfies the invariants above at every checkpoint; across a stop and resume, the
archive's rows before the resume are identical to an uninterrupted run's. The EFPE check is tests E and F in
`GWModel/EFPE/injection_rb_tests.sbatch`.

## Removing the window

To do once the archive is adopted (EFPE test E near the full-history result, F continuous across its resume).
"Keep" items are shared with the archive and must stay.

### BayesShip

| Where | What | Action |
|---|---|---|
| `bayesshipSampler.h` | `hotChainHistoryLength` | Remove |
| `bayesshipSampler.h/.cpp` | `historyWindowActive()` | Remove |
| `bayesshipSampler.h/.cpp` | `restoreHotHistory()` and its call in `sample()` | Remove |
| `bayesshipSampler.cpp` `trimHotHistory()` | the `historyWindowActive()` branch | Remove (keep the function: it trims to one row with the archive) |
| `bayesshipSampler.cpp` `writeCheckpoint()` | `j["historyWindow"]` and the `write_history_window` call | Remove |
| `dataUtilities.h/.cpp` | `write_history_window`, `read_history_window` | Remove |
| `GMMProposal.cpp` | the in-memory training path and the step-schedule refit, for hot chains | Simplify (still used by cold chains and before the archive fills) |
| `KDEProposal.cpp` | dropped-row handling (`rowsNotInMemory`) | Revisit: decide whether KDE learns from the archive |
| `docs/checkpointing.md` | `historyWindow.hdf5`, the window section and setting | Remove |
| `dataUtilities.h/.cpp` | `keepRecentHistory`, `rowsNotInMemory`, evidence offsets, `chainCapacity`, `extendChain` | **Keep** (used by the archive and by resume) |
| `bayesshipSampler.cpp` | `applyEvidenceTotals` | **Keep** |
| `bayesshipSampler.h` | `hotChainArchiveSize` default | Consider turning on by default (e.g. 4000) once the window is gone |

Old checkpoints that contain `historyWindow.hdf5` will still resume after the removal: the file is ignored and
the run continues with an empty archive (the NOTE path).

### GWAT

| Where | What | Action |
|---|---|---|
| `include/gwat/mcmc_gw.h` | `MCMC_modification_struct::hotChainHistoryLength` | Remove |
| `src/mcmc_gw.cpp` `set_checkpoint_options` | `sampler->hotChainHistoryLength = ...` | Remove |

### GWModel drivers (testing/GWModel)

| Where | What | Action |
|---|---|---|
| `EFPE/include/checkpoint_run.h`, `IMRPhenomD/include/checkpoint_run.h` | reading and printing `hot_chain_history_length` | Remove (both copies) |
| `EFPE/config/sampler.yaml`, `IMRPhenomD/config/sampler.yaml` | `hot_chain_history_length` | Remove; set `hot_chain_archive_size` |
| `injection_checkpointing.md` | `hot_chain_history_length` row | Remove |
| `EFPE/injection_rb_tests.sbatch` | presets A–D (window tests) | Remove or keep as history |
