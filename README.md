# myBalatroAI

An Intro to AI project that plays real runs of **Balatro** (Ante 1 through the Ante 8 Boss Blind) via the [BalatroBot](https://coder.github.io/balatrobot/latest/) JSON-RPC 2.0 API using only public information visible to a human player.

## Architecture & Algorithms

* **Greedy Best-First Search (Playing Hands):** Evaluates all legal 1–5 card combinations in hand using a Joker- and modifier-aware local scoring simulator (`scoring.py`) to select the highest-scoring play.
* **1-Ply Depth-Limited Search (Discarding):** Samples draws from the remaining unseen deck (`search.py`) to compare expected post-discard hand scores against playing immediately.
* **Hill-Climbing (Shop & Build Optimization):** Evaluates single-step shop neighbors (buying cards/vouchers/packs, selling Jokers, rerolling, or leaving) using a build evaluation function (`heuristics.py`).
* **Genetic Algorithm (Weight Tuning):** Evolves heuristic weights across live runs using blinds cleared and Ante 8 wins as fitness.

---

## Prerequisites & Installation

Before running the bot, install the required modding and Python tools listed in the [BalatroBot Installation Guide](https://coder.github.io/balatrobot/latest/installation/):

1. **Balatro (Steam):** A legitimate copy of Balatro installed on your system.
2. **uv (Python Package & Environment Manager):** Install `uv` so you can run `balatrobot` and `bot.py` cleanly without manual virtual environment setup.
3. **Lovely Injector:**
   * Download the latest Windows release of Lovely Injector (`lovely-x86_64-pc-windows-msvc.zip`).
   * Extract the DLL (`winmm.dll` in newer Lovely builds, or `version.dll` in older builds) directly into your Balatro installation directory alongside `Balatro.exe`.
4. **Steamodded & BalatroBot Lua Mod:**
   * Download **Steamodded** and the **BalatroBot** mod files.
   * Place both folders inside `%AppData%\Balatro\Mods\`.
   * *(Note: If using a newer Steamodded build with BalatroBot v1.5.2, ensure `G.GAME.viewed_back` is initialized before `:change_to(...)` in `Mods\balatrobot\src\lua\endpoints\start.lua`.)*

---

## Running the Bot

### 1. Start the BalatroBot Server

If Balatro is installed in the default `C:\Program Files (x86)\Steam\steamapps\common\Balatro` path with `version.dll`, you can start the server with:

```powershell
uvx balatrobot serve --fast
```

**Custom Drive / `winmm.dll` Setup:**  
If Balatro is installed on another drive (e.g., `D:\SteamLibrary\...`) or your Lovely Injector build uses `winmm.dll` instead of `version.dll`, explicitly pass `--love-path` and `--lovely-path`:

```powershell
uvx balatrobot serve --fast --love-path "D:\SteamLibrary\steamapps\common\Balatro\Balatro.exe" --lovely-path "D:\SteamLibrary\steamapps\common\Balatro\winmm.dll"
```

*(Omit `--fast` if you want to watch the game play at normal speed instead of 10x speed.)*

### 2. Run the AI Bot

Once `Balatro running on port 12346` appears in your first terminal, open a second terminal inside the project directory and run:

```powershell
uv run bot.py
```