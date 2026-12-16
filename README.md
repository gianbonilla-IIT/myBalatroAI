# myBalatroAI

An Intro to AI (CSC 171) project that plays real runs of **Balatro** (Ante 1 through the Ante 8 Boss Blind) via the [BalatroBot](https://coder.github.io/balatrobot/latest/) JSON-RPC 2.0 API using only public information visible to a human player.

## Architecture & Algorithms

* **Greedy Best-First Search (`search.py`):** Evaluates all legal 1–5 card combinations in hand using a Joker- and modifier-aware scoring simulator (`scoring.py`), Boss Blind rule filters, and behavioral utility adjustments to pick the highest-value play.
* **One-Ply Depth-Limited Search (`search.py`):** Evaluates candidate discards at a strict depth-1 lookahead horizon using sampled draws from the unseen remaining deck while protecting flush, straight, pair, and Joker-specific discard targets.
* **Steepest-Ascent Hill-Climbing (`search.py` & `heuristics.py`):** Iteratively selects single-step shop actions (buy, sell, swap, reroll, rearrange, or leave) that maximize build evaluation while preserving interest-capped economy reserves.
* **Simulated Annealing (`annealing.py`):** Optimizes the 14 scalar heuristic weights across real runs using a composite fitness function combining Ante 8 wins, blinds cleared, Ante reached, and log-scaled peak chips.

## Dataset & Experimental Results (`results/`)

All empirical benchmark logs and optimization trajectories used in the research paper are stored in the `results/` directory so evaluators can inspect and compare the configurations directly without re-running the game:

* **Aggregate Summaries (`results/summaries/`):** Contains the 50-episode validation summaries comparing the hand-crafted baseline against the Simulated Annealing-optimized weights:
  * `results/summaries/baseline_summary_20261216_064626.json` — Aggregate metrics (`win_rate`, `avg_ante`, `avg_blinds_cleared`, `avg_peak_chips`, `avg_final_score`, `fitness`) and `BASE_WEIGHTS` parameters.
  * `results/summaries/sa_best_summary_20261216_223301.json` — Aggregate metrics and tuned parameter vector (`sa_best`) selected from Iteration 14 of Simulated Annealing.
* **Per-Episode Metrics (`results/runs/`):** Episode-level CSV tables (`baseline_runs_20261216_064626.csv` and `sa_best_runs_20261216_223301.csv`) recording random seeds, win/loss flags, Ante reached, blinds cleared, peak round chips, execution duration, and final Joker loadouts on Ante 8 wins.
* **Action & Decision Traces (`results/decisions/`):** Complete JSON action logs (`baseline_decisions_20261216_064626.json` and `sa_best_decisions_20261216_223301.json`) detailing every play, discard, shop purchase/reroll, and booster pack pick across all 50 episodes per configuration.
* **Annealing Trajectory & Checkpoints (`results/annealing/`):** Iteration-by-iteration Simulated Annealing weight logs (`sa_weights_20261216_141202.json`).

## Prerequisites & Installation

Before running the bot, install the required modding and Python tools listed in the [BalatroBot Installation Guide](https://coder.github.io/balatrobot/latest/installation/):

1. **Balatro (Steam):** A legitimate copy of Balatro installed on your system.
2. **Python 3.11+ & `uv`:** Install [`uv`](https://docs.astral.sh/uv/) for dependency management so you can run `balatrobot` and the project scripts cleanly without manual virtual environment setup.
3. **Lovely Injector:**
   * Download the latest Windows release of Lovely Injector (`lovely-x86_64-pc-windows-msvc.zip`).
   * Extract the DLL (`winmm.dll` in newer Lovely builds, or `version.dll` in older builds) directly into your Balatro installation directory alongside `Balatro.exe`.
4. **Steamodded & BalatroBot Lua Mod:**
   * Download **Steamodded** and the **BalatroBot** mod files.
   * Place both folders inside `%AppData%\Balatro\Mods\`.

### Local BalatroBot Mod Patches

To prevent upstream BalatroBot Lua crashes and RPC timeouts during unattended multi-run benchmarks, apply the patched Lua endpoint files included in `patches/` to `%AppData%\Balatro\Mods\balatrobot\src\lua\endpoints\`:

```powershell
copy patches\*.lua "$env:APPDATA\Balatro\Mods\balatrobot\src\lua\endpoints\"
```

* **`start.lua` compatibility fix:** Ensures `G.GAME.viewed_back` is initialized before `:change_to(...)` when running BalatroBot v1.5.2 with newer Steamodded builds.
* **`pack.lua` nil-guard, Spectral pack & Blind-Skip hotfix:**
  * Guards `G.pack_cards.cards` checks across async selection callbacks to prevent `attempt to index field 'cards' (a nil value)` crashes when packs dissolve mid-transition.
  * Inspects the actual selected card rather than `cards[1]` and exempts **Black Hole** (`c_black_hole`) and **The Soul** (`c_soul`) from waiting on `G.hand` deal animations inside Celestial/Arcana packs.
  * Expands pack completion checks beyond `G.STATES.SHOP` to also accept `G.STATES.BLIND_SELECT` and `G.STATES.SELECTING_HAND` so booster packs opened via Blind Skip tags (e.g., Charm Tag, Ethereal Tag) return cleanly without timing out.

## Launching the BalatroBot Server

Start the local BalatroBot JSON-RPC server in a dedicated terminal window before running any Python scripts.

* **Default Steam installation (`C:` drive with `version.dll`):**

  ```powershell
  uvx balatrobot serve --fast
  ```

* **Custom installation path (e.g., `D:` drive with `winmm.dll`):**

  ```powershell
  uvx balatrobot serve --fast --love-path "D:\SteamLibrary\steamapps\common\Balatro\Balatro.exe" --lovely-path "D:\SteamLibrary\steamapps\common\Balatro\winmm.dll"
  ```

  *(Omit `--fast` if you want to watch animations at normal game speed instead of 10x speed.)*

Wait until the Balatro main menu finishes loading on screen (`Balatro running on port 12346`) before starting the bot.

## Running, Tuning & Benchmarking the Bot

Open a second terminal in the project root (`myBalatroAI`) while the server is running:

### 1. Single Run (`bot.py`)

Runs one episode using `BASE_WEIGHTS` and prints the final outcome (`won`, `ante`, `blinds_cleared`):

```powershell
uv run bot.py
```

### 2. Simulated Annealing Optimization (`annealing.py`)

Tunes the 14 heuristic weights starting from `BASE_WEIGHTS` and saves checkpoints to `results/annealing/sa_weights_<timestamp>.json`:

```powershell
uv run annealing.py
```

### 3. Multi-Run Benchmark (`benchmark.py`)

Evaluates the latest checkpoint in `results/annealing/` (or falls back to `BASE_WEIGHTS` if no checkpoint is present) across `num_runs=50` unseeded runs under strict Ante 9 victory verification:

```powershell
uv run benchmark.py
```

* **Live Telemetry (`verbose` mode):** Set `verbose=True` in `evaluate_weights(...)` at the bottom of `benchmark.py` to print real-time blind targets, hand/discard choices, shop Hill-Climbing steps, and booster pack picks in the terminal.
* **Saved Artifacts:** Each benchmark run writes three files into `results/`:
  * `summaries/<label>_summary_<timestamp>.json` — Aggregate win rate, average Ante reached, blinds cleared, peak chips, final score, composite fitness, and weights used.
  * `runs/<label>_runs_<timestamp>.csv` — Per-run seed, outcome, metrics, duration, and final Joker loadout on Ante 8 wins.
  * `decisions/<label>_decisions_<timestamp>.json` — Full sequence of actions taken per run (plus detailed Joker abilities on winning runs).