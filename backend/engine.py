"""Stockfish UCI wrapper via python-chess (skill, time, depth cap, human-like Elo, eval)."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import chess
import chess.engine

from backend.models import EngineSettings

logger = logging.getLogger(__name__)

SKILL_LABELS = {
    0: "Beginner",
    3: "Novice",
    6: "Casual",
    9: "Club",
    12: "Intermediate",
    15: "Advanced",
    18: "Expert",
    20: "Master",
}


def skill_label(level: int) -> str:
    chosen = "Beginner"
    for k in sorted(SKILL_LABELS):
        if level >= k:
            chosen = SKILL_LABELS[k]
    return chosen


def find_stockfish_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    repo_root = Path(__file__).resolve().parent.parent
    for cand in (
        explicit_path,
        os.environ.get("STOCKFISH_PATH"),
        str(repo_root / ".bin" / "stockfish" / "stockfish-macos-universal"),
        str(repo_root / ".bin" / "stockfish"),
        shutil.which("stockfish"),
        "/opt/homebrew/bin/stockfish",
        "/usr/local/bin/stockfish",
        "/usr/games/stockfish",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


class StockfishEngine:
    """Configurable UCI wrapper; degrades cleanly when Stockfish binary is absent."""

    def __init__(self, path: Optional[str] = None, settings: Optional[EngineSettings] = None) -> None:
        self.path = find_stockfish_binary(path)
        self.settings = settings or EngineSettings()
        self._engine: Optional[chess.engine.SimpleEngine] = None

    @property
    def is_available(self) -> bool:
        return self.path is not None

    @property
    def is_running(self) -> bool:
        return self._engine is not None

    def configure(self, settings: EngineSettings) -> None:
        self.settings = settings
        if self._engine is not None:
            self._apply_options()

    def _apply_options(self) -> None:
        if self._engine is None:
            return
        opts: Dict[str, object] = {}
        if self.settings.human_like and "UCI_LimitStrength" in self._engine.options:
            opts["UCI_LimitStrength"] = True
            if "UCI_Elo" in self._engine.options:
                opts["UCI_Elo"] = int(max(1320, min(3190, self.settings.target_elo)))
        else:
            if "UCI_LimitStrength" in self._engine.options:
                opts["UCI_LimitStrength"] = False
            if "Skill Level" in self._engine.options:
                opts["Skill Level"] = int(max(0, min(20, self.settings.skill_level)))
        if opts:
            try:
                self._engine.configure(opts)
            except Exception as exc:
                logger.warning("Failed to configure Stockfish options %s: %s", opts, exc)

    def start(self) -> bool:
        if self._engine is not None:
            return True
        if not self.path:
            self.path = find_stockfish_binary()
        if not self.path:
            return False
        try:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.path)
            self._apply_options()
            return True
        except Exception as exc:
            logger.warning("Stockfish failed to start: %s", exc)
            self._engine = None
            return False

    def choose_move(self, board: chess.Board) -> Optional[chess.Move]:
        if board.is_game_over():
            return None
        if self._engine is None and not self.start():
            return None
        assert self._engine is not None
        limit = chess.engine.Limit(
            time=self.settings.move_time,
            depth=self.settings.depth_cap,
        )
        try:
            res = self._engine.play(board, limit)
            return res.move
        except Exception as exc:
            logger.warning("Stockfish play() failed: %s", exc)
            return None

    def analyse(self, board: chess.Board, time_limit: float = 0.12) -> Tuple[Optional[float], Optional[str]]:
        """Return ``(cp_from_white, best_line_san)`` for the optional eval bar/best line toggle."""
        if board.is_game_over():
            return None, None
        if self._engine is None and not self.start():
            return None, None
        assert self._engine is not None
        try:
            info = self._engine.analyse(board, chess.engine.Limit(time=time_limit))
            score = info.get("score")
            cp_white: Optional[float] = None
            if score is not None:
                ws = score.white()
                if ws.is_mate():
                    m = ws.mate() or 0
                    cp_white = 100.0 if m > 0 else -100.0
                elif ws.score() is not None:
                    cp_white = round(float(ws.score()) / 100.0, 2)
            pv = info.get("pv") or []
            best_line = board.variation_san(pv[:4]) if pv else None
            return cp_white, best_line
        except Exception as exc:
            logger.debug("Stockfish analyse() failed: %s", exc)
            return None, None

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None
