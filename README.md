# myBalatroAI

An Intro to AI project that plays real runs of **Balatro** (Ante 1 through the Ante 8 Boss Blind) via the [BalatroBot](https://coder.github.io/balatrobot/latest/) JSON-RPC 2.0 API using only public information visible to a human player.

## Architecture & Algorithms

* **Greedy Best-First Search (`search.py`):** Evaluates all legal 1–5 card combinations in hand using a Joker- and modifier-aware scoring simulator (`scoring.py`) to pick the highest-value play.
* **1-Ply Depth-Limited Search (`search.py`):** Estimates expected post-discard hand improvements across Monte Carlo draws from the unseen remaining deck.
* **Hill-Climbing (`search.py` & `heuristics.py`):** Greedily selects single-step shop actions (buy, sell, reroll, rearrange, or leave) that maximize build evaluation while preserving economy.
* **Genetic Algorithm (`genetic.py`):** Evolves heuristic evaluation weights across real runs using blinds cleared and Ante 8 wins as fitness.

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

To prevent upstream BalatroBot Lua crashes and RPC timeouts during unattended multi-run benchmarks, two small local patches are applied inside `%AppData%\Balatro\Mods\balatrobot\src\lua\endpoints\`:

* **`start.lua` compatibility fix:** If using a newer Steamodded build with BalatroBot v1.5.2, ensure `G.GAME.viewed_back` is initialized before `:change_to(...)` in `Mods\balatrobot\src\lua\endpoints\start.lua`.
* **`pack.lua` nil-guard, Spectral pack & Blind-Skip hotfix:** In `Mods\balatrobot\src\lua\endpoints\pack.lua`:
  * Guard `G.pack_cards.cards` checks across the async selection callbacks to prevent `attempt to index field 'cards' (a nil value)` crashes when packs dissolve mid-transition.
  * Inspect the actual selected card rather than `cards[1]` and exempt **Black Hole** (`c_black_hole`) and **The Soul** (`c_soul`) from waiting on `G.hand` deal animations inside Celestial/Arcana packs.
  * Expand pack completion checks beyond `G.STATES.SHOP` to also accept `G.STATES.BLIND_SELECT` and `G.STATES.SELECTING_HAND` so booster packs opened via Blind Skip tags (e.g., Charm Tag, Ethereal Tag) return cleanly without timing out.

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

## Running & Benchmarking the Bot

Open a second terminal in the project root (`myBalatroAI`) while the server is running:

### 1. Single Run (`bot.py`)
Runs one episode using `BASE_WEIGHTS` and prints the final outcome (`won`, `ante`, `blinds_cleared`):
```powershell
uv run bot.py
```

### 2. Multi-Run Benchmark (`benchmark.py`)
Evaluates a weight configuration across multiple runs (`num_runs=5` by default) and tracks win rate (Ante 8 cleared), average ante reached, average blinds cleared, and average final score:
```powershell
uv run benchmark.py
```

* **Live Telemetry (`verbose` mode):** Set `verbose=True` in `evaluate_weights(...)` at the bottom of `benchmark.py` to print real-time blind targets, hand/discard choices, shop Hill-Climbing steps, and booster pack picks in the terminal.
* **Saved Artifacts:** Each benchmark run writes three files into `results/`:
  * `<label>_summary_<timestamp>.json` — Aggregate win rate, average ante, blinds cleared, score, and weights used.
  * `<label>_runs_<timestamp>.csv` — Per-run metrics and episode duration.
  * `<label>_decisions_<timestamp>.json` — Full sequence of actions taken per run.