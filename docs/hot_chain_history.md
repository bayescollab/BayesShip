# Hot-chain history archive

With `coldOnlyStorage` (non-RJ, `ensembleSize > 1`), only the cold chains go to the batch files. Differential
evolution (DE) and the GMM proposal still learn from each hot chain's own history, so the sampler has to decide
how much of that history to keep:

- **Archive** (`hotChainArchiveSize > 0`, the default 4000): a thinned copy of the chain's *whole* sampling
  history, saved with every checkpoint.
- **Archive off** (`hotChainArchiveSize = 0`): the chain keeps its whole history in memory. Memory and per-batch
  cost grow with the run, and the history is not saved, so after a resume the proposals learn only from the steps
  since the restart.

Until December 2026 the sampler instead kept a **window** of each hot chain's last `hotChainHistoryLength` steps.
The window was removed once the archive validated (below).

## Why the window was replaced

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
   Before that (the first batch, or longer for hot chains that take few steps per batch), and for cold chains,
   DE draws from the history in memory plus the burn-in history.
3. **GMM:** fitted to the archive, and refitted only when the archive has changed (`archiveVersion`), i.e. once
   per batch.
4. **Memory:** with the archive on, `trimHotHistory` keeps only each hot chain's current position; the dropped
   steps go into the evidence offsets (`keepRecentHistory`).
5. **Checkpoints:** `hotArchive.hdf5` (per chain: positions and their step numbers) plus `hotArchive` in
   `sampler.json` (size, and each chain's stride and next step). A resume restores the archive exactly; one with a
   different `hotChainArchiveSize` is refused. A checkpoint without an archive (from a run with the archive
   off, or from an older build with the window, whose `historyWindow.hdf5` is ignored) resumes with an empty
   archive and a NOTE.
6. **Cold chains:** unchanged (full history in memory, burn-in history in the DE pool).
7. **KDE proposal:** not adapted to the archive; with the archive on it only sees the current batch of a hot
   chain. GWAT does not use it.

Settings: `hotChainArchiveSize` (default 4000; 0 = off), `hotChainArchiveMinRows` (default 1000). In GWAT:
`MCMC_modification_struct::hotChainArchiveSize`; in the GWModel drivers: `hot_chain_archive_size` in
`sampler.yaml`.

## Validation

Toy model (12-D, two modes): with the archive off, the archive build reproduced the window-era build bit-for-bit; the archive satisfies the invariants above at every checkpoint; across a stop and resume, the
archive's rows before the resume are identical to an uninterrupted run's. The EFPE check was tests E and F in
`GWModel/EFPE/injection_rb_tests.sbatch` (archive 4000; F stopped after 99 batches and resumed):

| Run | History | Mode-B weight, second half | Late 20-batch blocks |
|---|---|---|---|
| A | full history | 0.49 | 0.50 0.52 0.50 0.54 |
| B | window 2000 | 0.23 | 0.24 0.25 0.27 0.25 |
| C | window 5000 | 0.30 | 0.27 0.36 0.35 0.37 |
| D | window 2000, resumed | 0.20 | 0.20 0.19 0.22 0.15 |
| E | archive 4000 | 0.45 | 0.51 0.50 0.52 0.43 0.47 |
| F | archive 4000, resumed | 0.41 | 0.48 0.45 0.47 0.42 |

At the end of E and F the mode-B share is 0.4-0.6 at every temperature, as with the full history (the windowed
runs stayed near 0.2 below T = 3). F's resume restored the archive and the weight shows no step at the resume.
The archive runs took longer than A to start moving into mode B (about 0.05 for the first 80-100 batches) but
then reached A's level. Batches took 150-165 s, as with the window.

Hot chains take different numbers of steps per batch (the thread pool steps chains independently; in EFPE the
chains at T ~ 3-12 are slowest). At F's batch 99, 36 of 508 hot chains had fewer than 1000 archived steps and
still used the burn-in fallback for DE; `hotChainArchiveMinRows` sets that threshold.

## Removal of the window (December 2026)

Removed: `hotChainHistoryLength`, `historyWindowActive`, `restoreHotHistory`, the window branch of
`trimHotHistory`, the `historyWindow` checkpoint entry and file (`write_history_window`, `read_history_window`);
in GWAT `MCMC_modification_struct::hotChainHistoryLength`; in the GWModel drivers the `hot_chain_history_length`
key. Kept, because the archive and resume use them: `keepRecentHistory`, `rowsNotInMemory`, the evidence offsets,
`chainCapacity`, `extendChain`, `applyEvidenceTotals`. The KDE proposal still learns only from the history in
memory (GWAT does not use it).
