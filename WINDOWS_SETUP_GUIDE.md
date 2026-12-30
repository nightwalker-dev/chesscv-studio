# ChessCV on Windows

## Yellow Board, YOLO Detection, and Stockfish

This guide is for a Windows 10 or Windows 11 PC. It explains how to run
ChessCV with the yellow calibration grid, the included YOLO piece-detection
weights, and a Windows Stockfish executable.

> [!IMPORTANT]
> The `.bin/stockfish/stockfish-macos-universal` file in the project archive
> is for macOS. Download or obtain a native Windows Stockfish executable
> (`stockfish-windows-x86-64.exe`) for Windows.

## 1. Install prerequisites

1. Install **Python 3.10 or newer** (64-bit) from
   https://www.python.org/downloads/windows/
2. During installation, select **Add python.exe to PATH**.
3. Install **Microsoft Visual C++ Redistributable** if a Python package or
   Windows Stockfish reports missing DLL files.
4. Use a 64-bit Windows webcam, phone webcam, or USB camera. Physical access
   to the camera is required for move detection.

You do not need Git.

## 2. Extract and open the project

1. Extract `yellow-yolo-stockfish-all-files.zip` to a short path, such as:

   ```text
   C:\ChessCV
   ```

2. Open **PowerShell**.
3. Change to the extracted folder:

   ```powershell
   cd C:\ChessCV
   ```

4. Confirm that these folders exist:

   ```text
   C:\ChessCV\models
   C:\ChessCV\frontend
   C:\ChessCV\backend
   ```

## 3. Create the Python environment

In PowerShell:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If `py -3.11` is unavailable, use:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The base install uses OpenCV and does not require installing PyTorch.

## 4. Install YOLO support

The archive already contains YOLO `.pt` weights, including
`models/yolo_pieces_best.pt`. YOLO support is **not required** for the base
ChessCV mode.

To enable the included YOLO detector:

```powershell
python -m pip install -e ".[yolo]"
```

On a low-RAM or low-specification PC, keep the base install and skip this step.
The project also marks Ultralytics/YOLO licensing as AGPL-3.0.

## 5. Install Stockfish for Windows

1. Download the official Stockfish Windows build from:
   https://stockfishchess.org/download/
2. Extract the archive.
3. Locate the Windows executable, normally named:

   ```text
   stockfish-windows-x86-64.exe
   ```

4. Move or copy it to:

   ```text
   C:\ChessCV\stockfish-windows-x86-64.exe
   ```

If Windows Security blocks the executable:

1. Open **Properties** on the executable.
2. Select **Unblock**, if shown.
3. Select **Apply**.

## 6. Start the application

With the virtual environment active:

```powershell
python -m chesscv --host 127.0.0.1 --port 8000 --stockfish "C:\ChessCV\stockfish-windows-x86-64.exe"
```

Keep the terminal open. Then open:

```text
http://127.0.0.1:8000/
```

To start with a specific webcam:

```powershell
python -m chesscv --host 127.0.0.1 --port 8000 --source 0 --stockfish "C:\ChessCV\stockfish-windows-x86-64.exe"
```

Use `--source 1` for a second camera. Use `--source mock` to test without a
camera.

To stop the app, return to the PowerShell window and press `Ctrl+C`.

## 7. Camera setup

Mount the camera directly above the board. The complete 8x8 board must be
visible, with the outer corners in frame.

Recommended camera position:

1. Use even, diffused lighting.
2. Avoid glare on shiny pieces.
3. Keep the board straight and fully visible.
4. Avoid moving the board or camera after calibration.
5. Complete hand/obstruction-free moves.

If no camera appears:

1. Open **Windows Settings → Privacy & security → Camera**.
2. Allow camera access for desktop apps.
3. Close Zoom, Teams, browser, and other apps using the camera.
4. Refresh the ChessCV page.
5. Select the camera in **Camera**.

## 8. Calibrate the yellow board grid

1. Open the **Camera** tab.
2. Select the camera.
3. Position the complete board in view.
4. Open **Calibrate**.
5. Click or drag the four outer board corners in these positions:
   - Top-left
   - Top-right
   - Bottom-right
   - Bottom-left
6. Confirm that the displayed 8x8 grid is correctly aligned.
7. The grid is yellow, as in the ChessCV interface.
8. Select **Confirm & Save Grid**.

Press `B` in the browser or use **Recalibrate Baseline** after:

- Changing room lighting
- Moving the camera
- Moving the board
- Turning on a lamp

## 9. Play

1. Start from a normal initial chess position.
2. Make a move on the physical board.
3. Remove your hand completely from the board area.
4. Press `Space`, `Enter`, or **Check My Move**.
5. Copy Stockfish's displayed reply onto the physical board.

Useful controls:

| Key | Action |
|---|---|
| `Space` or `Enter` | Check and verify the move |
| `B` | Recalibrate the baseline |
| `F` | Flip the digital board |
| `P` | Pause or resume clocks |
| `U` | Undo the last turn |
| `Esc` | Close a dialog |

## 10. Engine settings

Open **Engine** to configure:

- Strength / level
- Move time
- Search depth
- Human-like Elo, if enabled
- Evaluation and best-line display

The UI is designed to show Stockfish status separately from camera and move
detection status.

## 11. Troubleshooting

### Stockfish is not available

Check that the path is correct and that the binary is a Windows executable:

```powershell
Test-Path "C:\ChessCV\stockfish-windows-x86-64.exe"
```

If this returns `True`, restart with the exact path.

You can also set the path once for the current PowerShell session:

```powershell
$env:STOCKFISH_PATH = "C:\ChessCV\stockfish-windows-x86-64.exe"
python -m chesscv --host 127.0.0.1 --port 8000
```

### Camera shows red or no frame

- Verify Windows camera permissions.
- Close apps already using the camera.
- Try `--source 0` or `--source 1`.
- Confirm the camera is present in Windows Device Manager.

### The board grid is rotated or shifted

- Stop and reset to a clear starting position.
- Recalibrate all four corners.
- Press `B` after lighting changes.
- Keep the board and camera stationary.

### A move is not detected

- Remove the entire hand from frame.
- Wait for the "Auto-Tracking" status to settle.
- Press `Check My Move`.
- Recalibrate and make sure every square is visible.

### Port 8000 is already in use

Start ChessCV on another port:

```powershell
python -m chesscv --host 127.0.0.1 --port 8080 --stockfish "C:\ChessCV\stockfish-windows-x86-64.exe"
```

Then open `http://127.0.0.1:8080/`.

## 12. Optional: reset local app data

ChessCV stores its database and calibration under `data/`. Back up this folder
before resetting.

For a fresh start, close the app and remove or rename:

```text
C:\ChessCV\data\chesscv.db
C:\ChessCV\data\calibrations.json
```

Restart ChessCV afterward.
