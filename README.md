# NBA play-by-play → JSON with LoRA

A small, self-contained LoRA fine-tuning experiment. A 1.5B-parameter instruct model
([Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)) learns to turn one line of
NBA play-by-play into structured JSON:

```
Period: 4 | Clock: 2:01 | Wembanyama 27' 3PT Jump Shot (27 PTS) (Jones 6 AST)
```
```json
{"event": "made_shot", "player": "Victor Wembanyama", "points": 3, "assist": "Tre Jones", "shot_type": "3PT"}
```

Accuracy is measured before and after fine-tuning on two test sets:

* **in-season** - 500 lines from 40 held-out 2023-24 games (no game appears in both train and test);
* **out-of-season** - 500 lines from the 2019-20 season, where 27% of the shooters never appear in the 2023-24 training data.

The second set asks whether the model learned the *format* (which transfers to any season) or *memorised names*
(which doesn't). The full name is never in the input (`Wembanyama` → `Victor Wembanyama`), so the `player`
field can only be right if the model knows the player; `event`, `points`, `shot_type` and `assist`-vs-none can be read off the text.

Everything runs in one notebook on a free Google Colab T4 GPU (QLoRA: 4-bit base model + LoRA adapter).

## Results

TODO: fill in after running the notebook (it prints this table as markdown).

| metric | in-season base | in-season LoRA | out-of-season base | out-of-season LoRA |
|---|---|---|---|---|
| JSON valid | | | | |
| exact match | | | | |
| event | | | | |
| player | | | | |
| points | | | | |
| assist | | | | |
| shot_type | | | | |
| player (surname only) | | | | |
| player, seen in train | | | | |
| player, unseen in train | | | | |

## Data

Source: [shufinskiy/nba_data](https://github.com/shufinskiy/nba_data) - play-by-play archives collected from
stats.nba.com, regular season, files `datasets/nbastats_2023.tar.xz` (**2023-24**) and `datasets/nbastats_2019.tar.xz`
(**2019-20**). That repository is licensed under the **Apache License 2.0**. The underlying play-by-play data
originates from the NBA's stats.nba.com; this project uses it for non-commercial research and education.

`scripts/build_dataset.py` builds every file in `data/` (fixed seed 42; re-running reproduces them byte for byte):

| file | rows | contents |
|---|---|---|
| `data/train.jsonl` | 15,000 | 2023-24, sampled from 1,190 games |
| `data/test.jsonl` | 500 | 2023-24, from 40 held-out games |
| `data/test_other_season.jsonl` | 500 | 2019-20, sampled from 402 games |
| `data/sample.jsonl` | 20 | first 20 training rows, for a quick look |
| `data/stats.json` | - | every count below |

Rows are chat examples (`{"messages": [system, user, assistant]}`); the test files also carry a `meta` field with
the game id and event number.

**How labels are made.** Only shot and free-throw events (`EVENTMSGTYPE` 1 made FG, 2 missed FG, 3 free throw) with
exactly one of `HOMEDESCRIPTION`/`VISITORDESCRIPTION` filled are kept. Labels come from the structured columns:
`event` from `EVENTMSGTYPE` (free throws split by the `MISS` token), `player` = `PLAYER1_NAME`,
`assist` = `PLAYER2_NAME` on made field goals, `points`/`shot_type` from the `3PT`/`Free Throw` tokens.
Each row is then cross-checked and dropped if any check fails:

* points must equal the change in the running `SCORE` (made FGs and made FTs); misses must leave `SCORE` empty;
* `MISS`/`Free Throw` tokens must agree with `EVENTMSGTYPE`; `3PT` must agree with the shot distance (no 3PT under 22 ft, no 2PT at 26 ft+);
* `PLAYER2_NAME` must be present exactly when the text contains `(Name n AST)`, and its surname must be the one in that group;
* the `PLAYER1_NAME` surname must appear in the text.

| | 2023-24 | 2019-20 |
|---|---|---|
| games | 1,230 | 1,056 (season cut short by COVID-19) |
| shot/FT rows | 272,132 | 236,379 |
| dropped: duplicated event rows in the archive | 3 | 53 |
| dropped: both descriptions filled (blocked shots) | 12,649 | 10,346 |
| dropped: points ≠ score change | 20 | 18 |
| dropped: name in text ≠ name column | 0 | 467 (Enes Kanter, renamed Enes Freedom in 2021) |
| kept | 259,463 | 225,548 |
| `PLAYER2` present ⇔ `AST` in text: mismatch rate | 0.000% | 0.000% |

Event balance in train: made shot 5,899 · missed shot 5,945 · free throw made 2,457 · free throw missed 699.
Note that blocked shots (the text sits on both sides) are excluded by design, so the model never sees `BLOCK` lines.

## How to run

1. Push this repo to GitHub (public).
2. Open `nba_lora_colab.ipynb` in Colab (*File → Open notebook → GitHub*), pick *Runtime → Change runtime type → T4 GPU*.
3. In the configuration cell set `REPO_URL` to `https://raw.githubusercontent.com/<you>/<repo>/main`
   (or set `DATA_SOURCE = "upload"` and upload the three jsonl files).
4. *Runtime → Run all*. Roughly 45-75 minutes in total; the training cell prints its own estimate.

Rebuild the data locally (Python 3.11+, pandas):

```bash
pip install pandas
python scripts/build_dataset.py --raw-dir raw --out-dir data --download
```

Pinned library versions are in `requirements.txt`; the notebook installs the same versions and uses Colab's PyTorch.
`Llama-3.2-1B-Instruct` works as a drop-in alternative base model once you accept Meta's license on Hugging Face.

## Repository layout

```
nba_lora_colab.ipynb      # the whole experiment, with explanations
scripts/build_dataset.py  # raw stats.nba.com CSVs -> data/*.jsonl
data/                     # the generated datasets + stats.json
requirements.txt
```

---

This project was scaffolded with AI assistance (data pipeline, notebook and README drafts).
