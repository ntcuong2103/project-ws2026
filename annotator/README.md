# Hán-Nôm annotation review app

Review page boxes, inspect crops in a character gallery, correct characters, and save
human-verified labels. This copy runs from the course repository without cloning
`nom-ocr-inference` or installing its inference/training models. Internet access is
needed for the initial dependency installation.

## First launch: try the bundled demo

Start from the **course repository root**, the directory containing `pyproject.toml`
and `annotator/`. Follow [Week 1 onboarding](../labs/week-01-orientation/#3-clone-and-install-the-lab-repository)
first if you have not cloned the course repository or set up `uv`.

You need Python 3.10+, `uv`, Node.js **20.19+ (20.x) or 22.12+**, and npm.
Check `uv --version`, `node --version`, and `npm --version`. Node/npm are additional
requirements for this app; if missing on the lab server, ask staff to provision
that runtime before continuing.

On the lab server, first enter a CPU-only allocation:

```bash
srun --partition=gpu --account=lab \
     --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash
```

Run the following commands in that allocation, from your course repository root.
On your own computer use the same steps without `srun`.

Install the optional backend dependencies:

```bash
uv sync --extra annotator
```

Build the frontend:

```bash
cd annotator/frontend
npm ci
npm run build
cd ../..
```

The build includes the Hán-Nôm font. The backend serves the built app and API on
one port. Build again after frontend changes. For frontend development, use
`npm run dev` in `annotator/frontend` while the backend is running; Vite proxies
`/api` and `/static` to port 8000.

Create a demo in a **new directory outside Git**. On the lab server use your
existing Week 1 `LAB_WORKSPACE` (set it again if this is a new shell):

```bash
# Lab server: replace X with your assigned group number.
export LAB_WORKSPACE=/data/projectgX/lab-exercise
uv run --extra annotator python -m annotator.demo \
    --output "$LAB_WORKSPACE/review/week13-demo"
export ANNOTATOR_IMAGE_ROOT="$LAB_WORKSPACE/review/week13-demo/images"
export ANNOTATOR_LABELS_ROOT="$LAB_WORKSPACE/review/week13-demo/original"
export ANNOTATOR_LABELS_EDITED_ROOT="$LAB_WORKSPACE/review/week13-demo/edited"
uv run --extra annotator python -m uvicorn annotator.backend.main:app \
    --host 127.0.0.1 --port 8000
```

For a local computer, set `LAB_WORKSPACE` to an external data folder of your choice
instead of `/data/projectgX/lab-exercise`. The demo uses the bundled font and needs
no dataset, model checkpoint, submodule, or inference repository. It refuses to
replace existing directories; to reopen an existing demo, skip the generation
command and reuse its path exports.

Keep the server terminal open. For local runs, visit <http://localhost:8000>.
For server runs, follow the SSH tunnel instructions below in a **second terminal
on your own computer**. Then follow the [illustrated demo walkthrough](docs/DEMO-WALKTHROUGH.md):
open a page, correct and confirm labels, check saved edits after reload, and filter
the gallery. The walkthrough includes real app screenshots with numbered markings.
Output is saved to `$ANNOTATOR_LABELS_EDITED_ROOT/demo/page-01.txt`; originals stay unchanged.

## Prepare your own inputs

Use your assigned group number for `X`. Set these paths in the same shell that
will launch the backend. They are required; there are no dataset-path defaults.

```bash
export LAB_WORKSPACE=/data/projectgX/lab-exercise
export ANNOTATOR_IMAGE_ROOT="$LAB_WORKSPACE/review/week13/images"
export ANNOTATOR_LABELS_ROOT="$LAB_WORKSPACE/review/week13/original"
export ANNOTATOR_LABELS_EDITED_ROOT="$LAB_WORKSPACE/review/week13/edited"
```

These example directories are a review workspace. Stage your chosen pages and
pseudo-labels in the first two directories before launching. For each label set
or iteration, use a distinct original/edited directory pair. Existing reusable
image directories may instead be used directly. See the
[data contract](../docs/DATA-CONTRACT.md) for storage conventions.

```text
images/<volume>/<page>.jpg
original/<volume>/<page>.txt
edited/<volume>/<page>.txt       # created when a page is edited
```

Images must use the lowercase `.jpg` extension. Labels are UTF-8, one box per row:

```text
<character> <x> <y> <w> <h> <confidence> <box_id>
明 0.500000 0.500000 0.100000 0.080000 0.750000 17
```

Coordinates are YOLO-normalized center x/y and width/height in `[0, 1]`, **not
pixels**. Confidence is the original `s_i` in `[0, 1]`; `box_id` is an integer,
unique within a page. An unlabeled box has an empty character field: its row
starts with a space before x. Keep volume, page, and box IDs stable across
review. Convert other pipeline formats in your team repository before review.

Original labels are read-only inputs. Each edit writes a complete replacement
page under `ANNOTATOR_LABELS_EDITED_ROOT`; subsequent starts prefer that page
over the original. The output must be writable and must not overlap either
input directory. Input directories must exist at startup. Restart the backend
after changing paths or externally modifying labels, since its index is loaded
at startup. Use one backend process per review workspace.

## Run on the lab server

Use a CPU-only allocation following the [Slurm guide](../SLURM-QUICK-GUIDE.md).
If you are already in the allocation from the demo, reuse it; do not start a nested
allocation. For a new review session, request resources, then build/run inside it:

```bash
srun --partition=gpu --account=lab \
     --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash
# In the allocation: cd to the course repository and export the paths above.
uv run --extra annotator python -m uvicorn annotator.backend.main:app \
    --host 127.0.0.1 --port 8000
```

The partition name is `gpu`, but this command requests **no GPU**. For scheduled
sessions, put the same launch command and path exports in a CPU-only `sbatch`
script using the guide, with logs under your team data directory.

On your own computer, open an SSH tunnel using your usual lab SSH destination:

```bash
ssh -N -L 8000:127.0.0.1:8000 <your-lab-ssh-destination>
```

Visit <http://localhost:8000>. If another group uses server port 8000, choose a
free backend port and change the tunnel's destination port to match. For example,
with backend `--port 8013`, use `ssh -N -L 8000:127.0.0.1:8013 <your-lab-ssh-destination>`
and still visit `http://localhost:8000`. If local port 8000 is busy too, use
`-L 8013:127.0.0.1:8013` and visit `http://localhost:8013`. Stop the
backend with Ctrl+C and run `exit` to release an interactive allocation. When
running on your own computer, launch the same backend command without Slurm,
using local external data directories.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `No module named annotator` | Launch from the course root, not `annotator/` or `annotator/frontend/`. |
| Missing FastAPI or another backend package | Use `uv sync --extra annotator` and the documented `uv run --extra annotator ...` launch command. |
| Node engine/build error | Check `node --version` against the prerequisite above; run `npm ci` before `npm run build`. |
| Browser says frontend is not built | Run `npm run build` in `annotator/frontend`, then restart the backend. |
| `Set ANNOTATOR_...` or missing input directory | Export all three paths in the server shell and create/stage the two input directories before starting. |
| Empty sidebar or no boxes | Check `images/<volume>/<page>.jpg` and matching `original/<volume>/<page>.txt`; flat image folders, `.png`, `.JPG`, and notebook fixture CSVs are not this app's input format. Restart after staging data. |
| Gallery omits fractional-confidence boxes | Select status **Any**. **Unconfirmed** in the gallery filters exact flag `0`; it is not a filter for all scores below `1`. |
| Browser cannot connect | Keep the backend running, check its terminal for errors, and check the SSH tunnel and both port numbers. A server's `localhost` is different from your computer's. |
| `Address already in use` | Choose another backend port and update the tunnel as shown above. |
| Edits appear in the wrong run | Stop the backend and use a separate edited-output directory for each label set/iteration. |

## Review the Week 13 holdout

1. Freeze the original predictions and scores before editing. Save the sampled
   box identities with script type, confidence band, iteration/label set, seed,
   and sampling plan outside Git. Use `(volume, page, box_id)` as the key within
   each label set, not `box_id` alone. Include zero-confidence and unlabeled boxes.
2. Open a page from the sidebar or inspect crops in the gallery. Select a box,
   compare it with the page image, and correct the character. Editing the text
   saves on blur or Enter. **Confirm** writes flag `1`; **Unconfirmed** writes `0`.
   Shortcuts outside text fields: `1`/`0` change the flag, arrows/Tab move between
   boxes, and `E` focuses the character field.
3. Maintain a separate review ledger outside Git, for example CSV columns
   `label_set,iteration,volume,page,box_id,reviewed,verified_label`. Mark a box
   reviewed only after inspecting it, even when its original prediction is
   already correct. Record unresolved boxes explicitly and resolve them before
   reporting a fully verified holdout.
4. An original score of `1`, a page's edited status, and an output row's presence
   **do not establish review completion**. Each edited page also contains its
   unreviewed boxes. The app's flags mix original confidence and manual status;
   they cannot serve as the completion ledger or the evaluation confidence.
5. Join completed reviews back to the frozen originals by identity. The metric
   records use `predicted_label` and `confidence` from the original, and
   `verified_label` from human review. Set boolean `correct` by comparing the
   original prediction with the verified character (record any agreed Unicode
   normalization policy). An empty prediction is incorrect for a real character.
   Do not count a corrected prediction as originally correct. Parse CSV booleans
   explicitly; Python's `bool('false')` is `True`.
6. Compute threshold metrics and per-band precision using the original scores
   and the notebook helpers. Review both label sets with the documented sampling
   plan. Keep all holdout boxes excluded from subsequent training, and keep the
   originals, edits, ledger, and metrics out of Git.

The course notebook supplies metric and sampling helpers. Preparing your team's
manifest and joining its review ledger are part of the assessed project work.

## Maintainer checks

From the course repository root, run `uv run --extra annotator pytest tests/test_annotator.py`.
These tests use temporary synthetic pages and labels; they do not need a dataset.
The frontend checks are `npm run build` and `npm run lint` in `annotator/frontend`.

## Source and local adaptations

Copied from [`ntcuong2103/nom-ocr-inference`, `claude-edit`](https://github.com/ntcuong2103/nom-ocr-inference/tree/f9f46b61b5315424afc68b140707a97fb8609206/annotator),
commit `f9f46b61b5315424afc68b140707a97fb8609206`. Preserve upstream attribution and
any applicable asset notices when updating this copy.

Course adaptations: required external data-path configuration with startup
validation; standalone backend dependency extra; loopback default for direct
module launch; bounded frontend static-file lookup; a generated demo workspace; and these student setup and
holdout instructions. The upstream review API and UI are retained. Frontend
source and its lockfile are included; generated builds and dependencies are not.
