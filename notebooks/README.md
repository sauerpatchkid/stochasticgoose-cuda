# The Colab notebooks

One notebook per step of the project. Open one in Colab with *File → Open notebook → GitHub*:
this repo, branch `main`. Each notebook starts with what it does, what it needs and what it
downloads at the end: one zip with everything the run printed.

| Notebook | What it is for | Who runs it |
|---|---|---|
| `00_setup_check.ipynb` | Is this Colab session ready? Its apply run brings in new notebooks and docs | anyone; the apply run, Matt |
| `01_baseline.ipynb` | Part 0, the T4 baseline (outline; measured on Nov 19) | Matt |
| `02_aa_check.ipynb` | Does the measuring method see a difference that isn't there? | Matt |
| `03_D_float16.ipynb` | Part D, training in float16 | Matt |
| `04_level_check.ipynb` | Does a part leave the agent playing as well as before? The level check | Matt |
| `05_move_for_move_check.ipynb` | Does a part leave every move the same? (outline) | Matt |
| `06_part1_pick.ipynb` | Part 1, the `pick` kernel | the pick lane |
| `07_part1_expand.ipynb` | Part 1, the `expand` kernel | the expand lane |
| `08_A_gpu_pick.ipynb` | Part A, the move pick on the GPU (outline) | the pick lane |
| `09_B_compact_screens.ipynb` | Part B, compact screens (outline) | the expand lane |
| `10_E_tuned_kernels.ipynb` | Part E, the two kernels tuned (outline) | both lanes |
| `20_final_measurements.ipynb` | The report's numbers (outline) | Matt |

An outline has text cells only: what the step will do. It becomes the real notebook, under the
same name, when the step is built.

Don't edit the notebooks here. A new version of a notebook arrives as a whole, through the apply
run of `00_setup_check`. Colab keeps any copy you save in your own Drive, not here.

`colab_setup.ipynb` is the old single notebook. It stays until the numbered ones have replaced
it; use the numbered ones.
