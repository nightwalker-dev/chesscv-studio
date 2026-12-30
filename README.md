# ChessCV — Physical Chessboard vs. AI

A single-purpose application where you play on a **physical chessboard** and Stockfish plays on a **digital claymorphism board**. A background OpenCV camera thread verifies your moves and confirms you copied Stockfish's replies.

## Features
- **Authoritative state in `python-chess`**: never trusts vision to read the full position from scratch each frame.
- **Legal-move matching**: compares each capture against EVERY legal move (castling, en passant, promotion prompt, ambiguity/tie confirmation, and descriptive illegal-move warnings).
- **Zero-model baseline**: works immediately with CIE-LAB occupancy + color classification; optionally fuses a lightweight PyTorch CNN (`scripts/train.py`).
- **Auto hand-leave capture** (frame differencing + settle window) or manual `Space` / button trigger.
- **Real-time FastAPI + WebSocket backend** with SQLite user profiles, stats/charts, game history, move-by-move replay, PGN export, FEN copy, and Lichess analysis link.
- **Claymorphism UI**: zero runtime CDN dependencies, light & dark clay themes, chunky rounded SVG chess pieces, synthesized Web Audio sounds, chess clocks with presets/custom/timeout, responsive layout, keyboard shortcuts.

## Reference Repositories & License Review

Used as conceptual references (no code vendored directly):

| Repository | Purpose | License | Compatibility |
|---|---|---|---|
| [niklasf/python-chess](https://github.com/niklasf/python-chess) | Move legality, FEN, PGN, UCI | GPL-3.0+ | Used as PyPI package (`chess==1.11.2`). |
| [official-stockfish/Stockfish](https://github.com/official-stockfish/Stockfish) | Chess engine | GPL-3.0 | External subprocess via UCI. |
| [rondinellimorais/chess_recognition](https://github.com/rondinellimorais/chess_recognition) | Square slicing & classification ideas | Check repo LICENSE before copying | Reference only. |
| [maciejczyzewski/neural-chessboard](https://github.com/maciejczyzewski/neural-chessboard) | Board/line detection ideas | MIT | Compatible if credited. |
| [gudbrandtandberg/ChessVision](https://github.com/gudbrandtandberg/ChessVision) | Perspective warp & CNN pipeline ideas | Check repo LICENSE before copying | Reference only. |
| [dimasikson/chess-board-detector](https://github.com/dimasikson/chess-board-detector) | Board localization ideas | Check repo LICENSE before copying | Reference only. |
| [pjparties/chessAI](https://github.com/pjparties/chessAI) | End-to-end physical game flow | Check repo LICENSE before copying | Reference only. |
| [chessvision (PyPI)](https://pypi.org/project/chessvision/) | Board parsing | GPL-3.0 | Compatible with GPL-3.0 projects. |

> **Ultralytics YOLO** is intentionally **omitted** because it is licensed under **AGPL-3.0**; optional ML uses PyTorch (`BSD-3-Clause`).

## Setup

### 1. Python 3.10+ & Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional custom PyTorch CNN training:
# pip install -e ".[ml]"
```

### 2. Install Stockfish
- **macOS:** `brew install stockfish`
- **Ubuntu/Debian:** `sudo apt install stockfish`
- **Windows:** download from https://stockfishchess.org/download/ and add to `PATH` (or set `STOCKFISH_PATH`).

## One-Command Run
```bash
make run
# or:
python -m chesscv --host 127.0.0.1 --port 8000
```
Then open **http://127.0.0.1:8000/** in your browser.

Pass `--source 0` to auto-connect webcam 0, or `--stockfish /path/to/stockfish`.

## Camera Setup & Calibration Tips
- Mount the camera above the board so all 4 outer corners are visible.
- Use even, diffused lighting to avoid strong shadows or glossy glare.
- Open **Camera → Calibrate** in the sidebar: select your webcam (or `Mock Camera`), click the 4 outer corners (or click **ArUco Detect** with `DICT_4X4_50` markers `0,1,2,3`), check the warped 8×8 grid, and click **Save Calibration**.
- Press `B` (or **Recalibrate Baseline**) anytime room lighting changes.

## Optional Custom Piece-Type Model
```bash
python scripts/collect_data.py --source 0 --out datasets/my_board
python scripts/train.py --data datasets/my_board --out models/piece_cnn.pt --epochs 12
```
If `models/piece_cnn.pt` exists, ChessCV loads it automatically as a second signal alongside occupancy + color.

## Running Tests
```bash
pytest -v
```
All tests run cleanly without a webcam or physical board using `MockCamera` and synthetic rendered boards.

## Keyboard Shortcuts
- `Space` / `Enter` — Capture & verify move
- `B` — Recalibrate baseline
- `F` — Flip digital board
- `P` — Pause / resume clocks
- `U` — Undo last turn (with confirmation)
- `Esc` — Close modal or exit review mode

## Troubleshooting
- **Camera red / no frame:** verify camera index (`0`, `1`, ...), close apps using the webcam, and grant OS camera permissions.
- **Stockfish not found:** install Stockfish (`brew install stockfish`) or set `STOCKFISH_PATH`.
- **Low confidence / ambiguity:** pull your hand completely out of frame, reduce glare, and press `B` to refresh the baseline.

---

<div align="center">

**Tags & Hashtags:**
`#everythingaddyourself` `#chesscv` `#computervision` `#opencv` `#stockfish` `#fastapi` `#python` `#claymorphism`

</div>
