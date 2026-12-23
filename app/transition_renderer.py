"""Render an actual playable DJ-style transition clip using ffmpeg.

The renderer consumes a :class:`TransitionPlan` and two source audio files.
It does not modify recommendation logic; it only produces a transition artifact.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from app.transition_planner import TransitionPlan


class TransitionRenderError(RuntimeError):
    pass


@dataclass(frozen=True)
class RenderResult:
    output_path: Path
    duration_sec: float
    command: list[str]
    stdout: str
    stderr: str


class TransitionRenderer:
    def __init__(self, ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe"):
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin

    def _run(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise TransitionRenderError(
                f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr.strip()}"
            )
        return proc

    def probe_duration(self, path: Path) -> float | None:
        cmd = [
            self.ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        try:
            proc = self._run(cmd)
        except Exception:
            return None
        try:
            value = float((proc.stdout or "").strip())
        except ValueError:
            return None
        return value if value > 0 else None

    def probe_loudness_db(self, path: Path) -> float | None:
        """Measure integrated loudness (LUFS) via ffmpeg loudnorm analysis.

        This is used only for transition gain automation. It is not used by the
        recommendation engine.
        """
        cmd = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        # loudnorm prints JSON to stderr.
        text = proc.stderr or ""
        start = text.rfind("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
            return float(payload["input_i"])
        except Exception:
            return None

    def render(
        self,
        *,
        from_audio: Path,
        to_audio: Path,
        plan: TransitionPlan,
        output_path: Path,
    ) -> RenderResult:
        if not from_audio.exists():
            raise TransitionRenderError(f"Source audio missing: {from_audio}")
        if not to_audio.exists():
            raise TransitionRenderError(f"Target audio missing: {to_audio}")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        overlap = max(1.0, float(plan.overlap_sec))
        from_window = max(overlap + 0.5, float(plan.from_window_sec))
        to_window = max(overlap + 0.5, float(plan.to_window_sec))
        start = max(0.0, float(plan.transition_start_sec))

        # Loudness/gain compensation
        gain_to = float(plan.volume_automation.get("to_gain_db", 0.0))

        # Tempo adjustment for the incoming track (small nudge only, planned).
        atempo = float(plan.tempo_factor)
        atempo_filter = ""
        if abs(atempo - 1.0) >= 0.001:
            # ffmpeg atempo supports 0.5..2.0; plan already constrains this.
            atempo_filter = f",atempo={atempo:.5f}"

        # EQ/mix filters. We keep it simple and robust.
        bass_hz = int(plan.eq_plan.get("bass_crossover_hz", 180))
        duck_prev = float(plan.eq_plan.get("duck_prev_bass_db", -1.5))
        duck_next = float(plan.eq_plan.get("duck_next_bass_db", -2.0))
        apply_eq = bool(plan.eq_plan.get("apply_eq", True))

        prev_chain = (
            f"[0:a]atrim=start={start:.3f}:duration={from_window:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d=0.15,afade=t=out:st={max(0.0, from_window - overlap):.3f}:d={overlap:.3f}:curve=tri"
        )
        next_chain = (
            f"[1:a]atrim=start=0:duration={to_window:.3f},asetpts=PTS-STARTPTS"
            f"{atempo_filter},"
            f"volume={gain_to:+.2f}dB,"
            f"afade=t=in:st=0:d={overlap:.3f}:curve=tri,afade=t=out:st={max(0.0, to_window - 0.15):.3f}:d=0.15"
        )

        if apply_eq:
            # Split lows/highs and duck lows during overlap to avoid bass clashes.
            # We approximate "during overlap" by shaping the full short window; the
            # window itself is only the transition region so this is controlled.
            prev_chain += (
                f",asplit=2[prevlo_src][prevhi_src];"
                f"[prevlo_src]lowpass=f={bass_hz},volume={duck_prev:+.2f}dB[prevlo];"
                f"[prevhi_src]highpass=f={bass_hz}[prevhi];"
                f"[prevlo][prevhi]amix=inputs=2:normalize=0[prev]"
            )
            next_chain += (
                f",asplit=2[nextlo_src][nexthi_src];"
                f"[nextlo_src]lowpass=f={bass_hz},volume={duck_next:+.2f}dB[nextlo];"
                f"[nexthi_src]highpass=f={bass_hz}[nexthi];"
                f"[nextlo][nexthi]amix=inputs=2:normalize=0[next]"
            )
            mix_inputs = "[prev][next]"
        else:
            prev_chain += "[prev]"
            next_chain += "[next]"
            mix_inputs = "[prev][next]"

        filter_complex = (
            prev_chain + ";" + next_chain + ";"
            + f"{mix_inputs}amix=inputs=2:duration=longest:normalize=0,"
            + "alimiter=limit=0.95:attack=5:release=50,"
            + "loudnorm=I=-14:TP=-1.5:LRA=11[out]"
        )

        cmd = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-y",
            "-i",
            str(from_audio),
            "-i",
            str(to_audio),
            "-filter_complex",
            filter_complex,
            "-map",
            "[out]",
            "-t",
            f"{to_window:.3f}",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(output_path),
        ]

        proc = self._run(cmd)
        rendered_duration = self.probe_duration(output_path) or to_window
        return RenderResult(
            output_path=output_path,
            duration_sec=round(rendered_duration, 3),
            command=cmd,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
