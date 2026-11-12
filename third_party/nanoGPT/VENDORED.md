# Vendored nanoGPT

- **Source:** https://github.com/karpathy/nanoGPT
- **Commit:** `3adf61e154c3fe3fca428ad6bc3818b27a3b8291` (2025-11-12, "Update README to mention nanochat and deprecation")
- **Fetched:** 2026-11-12
- **License:** MIT, in `LICENSE` here.

Only the files training uses are vendored, unmodified in the first commit that adds them:

| File | SHA-256 at the pinned commit |
|---|---|
| `model.py` | `7c01703240dbec5d554527dc666e35b3df8391d0b117fddc07afcf325a21d11c` |
| `train.py` | `413bd97b40bb400a2a0d01230e2946f056c263ebac1b7281c2367d964a123085` |
| `configurator.py` | `5cc23aca26b4ab3c0d9e5f82740f4781f9444f42718c15abcee70d93c5aabe8f` |
| `LICENSE` | `a59ec5cdb1c1e447e5266a014b3e7ded511f8d6e5a08931e931c87490ff821fe` |

Not vendored: `sample.py`, `bench.py`, `config/`, `data/`, the notebooks and assets.

Our changes come in later commits of their own (D-006), so `git diff` against the vendoring commit shows exactly what we changed. They touch only data loading, checkpoint contents and the evaluation-checkpoint schedule (design.md §5). `runs.nanogpt_commit` records the pinned commit above.
