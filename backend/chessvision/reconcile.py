"""Step 5: Reconcile 12-class YOLO detections with python-chess game state.

Rules:
- Never silently overwrite the game state or suppress a camera disagreement.
- Hidden/occluded pieces unseen by the detector are explicitly marked "from game state",
  NEVER "detected".
- Visible disagreements (wrong piece type/color, unexpected extra piece, or missing
  unobstructed piece) are returned in `disagreements` so the UI asks the player.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np

from .config import DEFAULT_CONFIG, VisionConfig
from .geometry import BoardGeometry
from .piece_tracker import PieceRegistry
from .yolo_classes import SHORT_LABEL, chess_piece_to_name, piece_to_class_id
from .yolo_detector import ConsensusSquare


def _expected_yolo_class_and_name(piece: chess.Piece, physical_colors_swapped: bool = False) -> Tuple[int, str]:
    if not physical_colors_swapped:
        return piece_to_class_id(piece), chess_piece_to_name(piece)
    flipped_piece = chess.Piece(piece.piece_type, not piece.color)
    return piece_to_class_id(flipped_piece), chess_piece_to_name(flipped_piece)


def compute_ray_occluders(geom: BoardGeometry, pdict: Dict[int, int]) -> Dict[int, int]:
    """Identify front-to-back piece overlap pairs `{sq_back: sq_front}` in 2D camera projection.

    When a nearer piece (`y1_front > y1_back + 4`) horizontally overlaps >= 38% of `sq_back`'s
    silhouette width and covers >= 24% of `sq_back`'s lower silhouette height, `sq_front` visually
    overlaps in front of `sq_back` along the camera's line of sight.
    """
    sils: Dict[int, Tuple[float, float, float, float]] = {
        s: geom.silhouette(s, pt) for s, pt in pdict.items()
    }
    occluders: Dict[int, int] = {}
    for sq_b, sb in sils.items():
        bx0, by0, bx1, by1 = float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])
        bw = max(6.0, bx1 - bx0)
        bh = max(6.0, by1 - by0)
        best_cov = 0.0
        best_front: Optional[int] = None
        for sq_f, sf in sils.items():
            if sq_f == sq_b:
                continue
            fx0, fy0, fx1, fy1 = float(sf[0]), float(sf[1]), float(sf[2]), float(sf[3])
            # Front piece must sit closer to the camera (lower down in image -> larger y1)
            if fy1 <= by1 + 4.0:
                continue
            ix0, ix1 = max(bx0, fx0), min(bx1, fx1)
            if ix1 <= ix0:
                continue
            horiz_frac = (ix1 - ix0) / bw
            if horiz_frac < 0.38:
                continue
            iy0, iy1 = max(by0, fy0), min(by1, fy1)
            if iy1 <= iy0:
                continue
            vert_frac = (iy1 - iy0) / bh
            cov = horiz_frac * vert_frac
            if vert_frac >= 0.24 and cov > best_cov:
                best_cov = cov
                best_front = sq_f
        if best_front is not None:
            occluders[sq_b] = best_front
    return occluders


def reconcile_detections_with_game(
    consensus: Dict[int, ConsensusSquare],
    board: chess.Board,
    geom: BoardGeometry,
    registry: PieceRegistry,
    config: VisionConfig | None = None,
    disagreement_conf_thr: float = 0.55,
    unobstructed_vis_thr: float = 0.72,
    physical_colors_swapped: bool = False,
    logpost: Optional[np.ndarray] = None,
    piece_memory: Optional[Any] = None,
    frame_bgr: Optional[np.ndarray] = None,
    gain: float = 1.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (pieces_list, disagreements_list).

    Fuses 12-class YOLO consensus with SquareModel color/occupancy posteriors (`logpost`),
    3D front-to-back ray-occlusion relationships (`occluders`), and `PieceShapeAndEmptyMemory`
    (individual piece size/shape/asymmetry biometrics + per-square empty-block memory):
    - Refines `logpost` with spatially interpolated per-square empty baselines & tile flatness
      when `piece_memory` and `frame_bgr` are provided.
    - Uses remembered piece size/shape distinction to confirm ambiguous same-color detections
      and attaches biometric traits (`rel_height`, `asymmetry`, `id_similarity`).
    """
    cfg = config or DEFAULT_CONFIG
    pdict = {s: p.piece_type for s, p in board.piece_map().items()}
    vis = geom.visibility(pdict)
    occluders = compute_ray_occluders(geom, pdict)

    if logpost is not None and piece_memory is not None and frame_bgr is not None:
        logpost = piece_memory.refine_empty_and_color_logpost(frame_bgr, geom, logpost, gain=gain)

    pieces: List[Dict[str, Any]] = []
    disagreements: List[Dict[str, Any]] = []

    for sq in range(64):
        sq_name = chess.square_name(sq)
        game_piece = board.piece_at(sq)
        det = consensus.get(sq)
        v = float(vis[sq])
        pid = registry.get_id(sq)
        occ_front_sq = occluders.get(sq)
        occ_front_name = chess.square_name(occ_front_sq) if occ_front_sq is not None else None

        p_empty = float(np.exp(logpost[sq, 0])) if logpost is not None else None
        p_white = float(np.exp(logpost[sq, 1])) if logpost is not None else None
        p_black = float(np.exp(logpost[sq, 2])) if logpost is not None else None

        if game_piece is not None and det is not None:
            exp_cid, exp_name = _expected_yolo_class_and_name(game_piece, physical_colors_swapped)
            exp_phys_col = exp_name.split("_", 1)[0]
            game_logical_name = chess_piece_to_name(game_piece)
            same_color = det.color == exp_phys_col
            # Same-color piece-type confusion or front-piece overlap bleed requires high confidence to flag
            eff_thr = 0.78 if same_color else disagreement_conf_thr
            if occ_front_sq is not None and v <= unobstructed_vis_thr:
                eff_thr = max(eff_thr, 0.86)
            # Clamp visual box bottom if a front piece overlaps below this behind piece
            clean_box = list(det.box_full)
            if occ_front_sq is not None:
                sil_own = geom.silhouette(sq, game_piece.piece_type)
                if clean_box[3] > float(sil_own[3]) + 6.0:
                    clean_box[3] = round(float(sil_own[3]), 1)
            if det.class_id == exp_cid:
                pieces.append({
                    "piece_id": pid,
                    "square": sq_name,
                    "sq_index": sq,
                    "color": "white" if game_piece.color else "black",
                    "piece_type": det.piece_type,
                    "name": SHORT_LABEL[game_logical_name],
                    "confidence": det.confidence,
                    "source": "detected",
                    "state": "detected",
                    "votes": f"{det.votes}/{det.frames_used}",
                    "visibility": round(v, 3),
                    "occluded_by": occ_front_name,
                    "box": clean_box,
                    "base_px": det.base_px,
                })
            elif det.confidence >= eff_thr:
                pieces.append({
                    "piece_id": pid,
                    "square": sq_name,
                    "sq_index": sq,
                    "color": det.color,
                    "piece_type": det.piece_type,
                    "name": SHORT_LABEL[det.class_name],
                    "confidence": det.confidence,
                    "source": "disagreement",
                    "state": "disagreement",
                    "expected": game_logical_name,
                    "votes": f"{det.votes}/{det.frames_used}",
                    "visibility": round(v, 3),
                    "occluded_by": occ_front_name,
                    "box": clean_box,
                    "base_px": det.base_px,
                })
                disagreements.append({
                    "square": sq_name,
                    "kind": "type_or_color_mismatch",
                    "game_expected": game_logical_name,
                    "camera_saw": det.class_name,
                    "camera_confidence": det.confidence,
                    "message": f"{sq_name}: game has {game_logical_name}, camera detected {det.class_name} ({det.confidence:.0%}).",
                })
            else:
                # Check remembered piece size/shape distinction when same-color type was slightly uncertain in YOLO
                shape_confirmed = False
                shape_info: Optional[Dict[str, Any]] = None
                if same_color and piece_memory is not None and frame_bgr is not None:
                    shape_info = piece_memory.score_piece_distinction(
                        frame_bgr, geom, sq, exp_phys_col, box_override=clean_box, piece_id=pid, gain=gain
                    )
                    if shape_info.get("ok") and (
                        shape_info.get("best_class_id") == exp_cid
                        or (shape_info.get("id_similarity") or 0.0) >= 0.62
                    ):
                        shape_confirmed = True

                st_lbl = (
                    "shape+color verified"
                    if shape_confirmed
                    else (f"behind {occ_front_name}" if occ_front_name else ("color tracked" if same_color else "from game state"))
                )
                pieces.append({
                    "piece_id": pid,
                    "square": sq_name,
                    "sq_index": sq,
                    "color": "white" if game_piece.color else "black",
                    "piece_type": game_logical_name.split("_", 1)[1],
                    "name": SHORT_LABEL[game_logical_name],
                    "confidence": shape_info.get("confidence", det.confidence) if (shape_confirmed and shape_info) else det.confidence,
                    "source": "detected" if shape_confirmed else "from game state",
                    "state": st_lbl,
                    "visibility": round(v, 3),
                    "occluded_by": occ_front_name,
                    "rel_height": shape_info.get("rel_height") if shape_info else None,
                    "box": clean_box if same_color else [round(float(x), 1) for x in geom.silhouette(sq, game_piece.piece_type)],
                    "base_px": det.base_px if same_color else None,
                })

        elif game_piece is not None and det is None:
            exp_name = chess_piece_to_name(game_piece)
            color_str, ptype_str = exp_name.split("_", 1)
            x0, y0, x1, y1 = geom.silhouette(sq, game_piece.piece_type)
            is_hidden = (v <= cfg.visibility_seen_thr) or (occ_front_sq is not None)
            p_exp = (p_white if game_piece.color == chess.WHITE else p_black) if logpost is not None else None
            # When SquareModel confirms a piece is present (not empty) or a front piece overlaps this square, never report false missing!
            color_confirmed = (logpost is not None) and (p_empty is not None) and (p_empty < 0.82)
            if is_hidden or v < unobstructed_vis_thr or color_confirmed:
                st_lbl = f"behind {occ_front_name}" if occ_front_name else ("color tracked" if color_confirmed else "from game state")
                pieces.append({
                    "piece_id": pid,
                    "square": sq_name,
                    "sq_index": sq,
                    "color": color_str,
                    "piece_type": ptype_str,
                    "name": SHORT_LABEL[exp_name],
                    "confidence": round(p_exp, 3) if (color_confirmed and p_exp is not None) else None,
                    "source": "from game state",
                    "state": st_lbl,
                    "visibility": round(v, 3),
                    "occluded_by": occ_front_name,
                    "box": [round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1)],
                    "base_px": None,
                })
            else:
                pieces.append({
                    "piece_id": pid,
                    "square": sq_name,
                    "sq_index": sq,
                    "color": color_str,
                    "piece_type": ptype_str,
                    "name": SHORT_LABEL[exp_name],
                    "confidence": 0.0,
                    "source": "disagreement",
                    "state": "missing",
                    "expected": exp_name,
                    "visibility": round(v, 3),
                    "occluded_by": occ_front_name,
                    "box": [round(float(x0), 1), round(float(y0), 1), round(float(x1), 1), round(float(y1), 1)],
                    "base_px": None,
                })
                disagreements.append({
                    "square": sq_name,
                    "kind": "missing_on_camera",
                    "game_expected": exp_name,
                    "camera_saw": "empty",
                    "camera_confidence": round(p_empty, 3) if p_empty is not None else 0.0,
                    "message": f"{sq_name}: game expects {exp_name}, but camera sees empty (vis {v:.0%}).",
                })

        elif game_piece is None and det is not None and det.confidence >= disagreement_conf_thr and v > cfg.visibility_seen_thr:
            # Suppress phantom bleed from an occupied front/back neighbor whose tall silhouette crosses this empty square
            if logpost is not None and p_empty is not None and p_empty > 0.78 and det.confidence < 0.82:
                continue
            pieces.append({
                "piece_id": None,
                "square": sq_name,
                "sq_index": sq,
                "color": det.color,
                "piece_type": det.piece_type,
                "name": SHORT_LABEL[det.class_name],
                "confidence": det.confidence,
                "source": "disagreement",
                "state": "unexpected",
                "expected": "empty",
                "votes": f"{det.votes}/{det.frames_used}",
                "visibility": round(v, 3),
                "box": det.box_full,
                "base_px": det.base_px,
            })
            disagreements.append({
                "square": sq_name,
                "kind": "unexpected_piece",
                "game_expected": "empty",
                "camera_saw": det.class_name,
                "camera_confidence": det.confidence,
                "message": f"{sq_name}: game expects empty, camera detected {det.class_name} ({det.confidence:.0%}).",
            })

    return pieces, disagreements


def compute_piece_counts(pieces: List[Dict[str, Any]], board: chess.Board) -> Dict[str, int]:
    """Summarize expected vs camera-confirmed piece counts per team so missing YOLO boxes never lose count."""
    exp_w = sum(1 for p in board.piece_map().values() if p.color == chess.WHITE)
    exp_b = sum(1 for p in board.piece_map().values() if p.color == chess.BLACK)
    yolo_det = 0
    color_trk = 0
    occl = 0
    disag = 0
    conf_w = 0
    conf_b = 0
    for p in pieces:
        src = p.get("source")
        st = p.get("state")
        if src == "disagreement":
            disag += 1
            continue
        if src == "detected":
            yolo_det += 1
        elif st == "color tracked":
            color_trk += 1
        else:
            occl += 1
        if p.get("color") == "white":
            conf_w += 1
        elif p.get("color") == "black":
            conf_b += 1
    return {
        "expected_total": exp_w + exp_b,
        "expected_white": exp_w,
        "expected_black": exp_b,
        "confirmed_total": conf_w + conf_b,
        "confirmed_white": conf_w,
        "confirmed_black": conf_b,
        "yolo_detected": yolo_det,
        "color_tracked": color_trk,
        "occluded": occl,
        "disagreements": disag,
    }


def score_legal_moves_with_detector(
    board: chess.Board,
    consensus: Dict[int, ConsensusSquare],
    bonus_per_match: float = 0.35,
    physical_colors_swapped: bool = False,
) -> Dict[str, float]:
    """Conservative 12-class tie-breaker fused into MoveInferer.
    Never rewards missing YOLO boxes (avoiding false bias when YOLO misses an occluded piece)."""
    scores: Dict[str, float] = {}
    if not consensus:
        return scores
    type_names = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
    for mv in board.legal_moves:
        mover = board.piece_at(mv.from_square)
        if mover is None:
            continue
        if physical_colors_swapped:
            exp_col = "black" if mover.color == chess.WHITE else "white"
        else:
            exp_col = "white" if mover.color == chess.WHITE else "black"
        exp_t = type_names[mv.promotion or mover.piece_type]
        sc = 0.0

        # Only apply evidence where YOLO actually detected a piece on the destination square
        det_to = consensus.get(mv.to_square)
        if det_to is not None:
            if det_to.color == exp_col and det_to.piece_type == exp_t:
                sc += 1.6 * det_to.confidence * bonus_per_match
            elif det_to.color == exp_col:
                sc += 1.0 * det_to.confidence * bonus_per_match
            else:
                sc -= 1.0 * det_to.confidence * bonus_per_match

        scores[mv.uci()] = round(sc, 3)
    return scores


def estimate_fen_from_camera(
    consensus: Dict[int, ConsensusSquare],
    logpost: "np.ndarray | None",
    current_board: chess.Board,
    geom: BoardGeometry,
    physical_colors_swapped: bool = False,
) -> str:
    """Build a valid board FEN from 12-class YOLO consensus + SquareModel occupancy posteriors,
    preserving hidden/occluded pieces from `current_board`. Used ONLY when the player explicitly
    clicks 'Sync Board to Camera' on a disagreement prompt (never silent)."""
    import numpy as np

    from .yolo_classes import class_id_to_chess_piece

    pdict = {s: p.piece_type for s, p in current_board.piece_map().items()}
    vis = geom.visibility(pdict)
    new_board = chess.Board.empty()

    for sq in range(64):
        det = consensus.get(sq)
        occ_state = 0
        occ_conf = 0.0
        if logpost is not None:
            obs = int(np.argmax(logpost[sq]))
            occ_state = obs
            occ_conf = float(np.exp(logpost[sq, obs]))

        if det is not None and det.confidence >= 0.25:
            cp = class_id_to_chess_piece(det.class_id)
            if physical_colors_swapped:
                cp = chess.Piece(cp.piece_type, not cp.color)
            # Do not place pawns on rank 1 or rank 8 (invalid FEN)
            if cp.piece_type == chess.PAWN and chess.square_rank(sq) in (0, 7):
                cp = chess.Piece(chess.BISHOP, cp.color)
            new_board.set_piece_at(sq, cp)
        elif logpost is not None and vis[sq] > 0.55 and occ_state == 0 and occ_conf > 0.65:
            # Visibly empty square
            continue
        elif logpost is not None and vis[sq] > 0.55 and occ_state in (1, 2) and occ_conf > 0.70:
            side = chess.WHITE if occ_state == 1 else chess.BLACK
            prev_p = current_board.piece_at(sq)
            if prev_p is not None and prev_p.color == side:
                new_board.set_piece_at(sq, prev_p)
            else:
                default_pt = chess.ROOK if chess.square_rank(sq) in (0, 7) else chess.PAWN
                new_board.set_piece_at(sq, chess.Piece(default_pt, side))
        elif vis[sq] <= 0.55 and current_board.piece_at(sq) is not None:
            # Occluded square: keep game-state piece
            new_board.set_piece_at(sq, current_board.piece_at(sq))

    # Guarantee each side has exactly one King so python-chess accepts the position
    for color in (chess.WHITE, chess.BLACK):
        kings = list(new_board.pieces(chess.KING, color))
        if len(kings) > 1:
            # Keep the king matching current_board or first one, demote extra kings to Queen
            keep = next((k for k in kings if current_board.piece_at(k) == chess.Piece(chess.KING, color)), kings[0])
            for k in kings:
                if k != keep:
                    new_board.set_piece_at(k, chess.Piece(chess.QUEEN, color))
        elif len(kings) == 0:
            old_kings = list(current_board.pieces(chess.KING, color))
            fallback_sq = old_kings[0] if old_kings else (chess.E1 if color == chess.WHITE else chess.E8)
            new_board.set_piece_at(fallback_sq, chess.Piece(chess.KING, color))

    new_board.turn = current_board.turn
    new_board.clear_stack()
    return new_board.fen()
