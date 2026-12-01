"""Speaker analysis: how someone speaks, word by word.

Given 16 kHz mono audio and Whisper word timings, this finds:
  - stressed (emphasised) words: louder, higher-pitched or stretched compared with nearby words
  - pauses between words
  - subtitle-style lines and the pace of each line
It also compares a learner's attempt at a line with the speaker's version.
Everything here is measured from the audio; no AI guessing.
"""

import re
from difflib import SequenceMatcher

import numpy as np

SR = 16000
LINE_PAUSE = 0.45     # a gap this long ends a subtitle line
PAUSE_MIN = 0.30      # a gap this long counts as a deliberate pause
MAX_LINE_WORDS = 14

STOPWORDS = set("""a an the and or but so of to in on at by for with from as is am are was were be been being it its
this that these those i you he she we they me him her us them my your his our their do does did have has had
not no if then than there here what which who whom when where how all any can could would should will shall may
might must just very really also too up down out over into about like um uh er ah oh well yeah okay""".split())


def norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def syllables(word: str) -> int:
    w = norm(word)
    if not w:
        return 1
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 and not w.endswith("le") else 0)
    return max(1, n)


def _pitch_track(audio: np.ndarray, start: float, end: float) -> np.ndarray:
    """Fundamental frequency (Hz) of voiced 40 ms frames inside [start, end], by autocorrelation."""
    a, b = int(start * SR), int(end * SR)
    seg = audio[a:b]
    frame, hop = 640, 320
    if len(seg) < frame:
        return np.array([])
    idx = np.arange(0, len(seg) - frame + 1, hop)
    frames = np.stack([seg[i:i + frame] for i in idx]).astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    frames *= np.hanning(frame)
    spec = np.fft.rfft(frames, n=2048)
    ac = np.fft.irfft(np.abs(spec) ** 2)[:, :frame]
    lo, hi = SR // 400, SR // 70  # 70-400 Hz voice range
    r0 = ac[:, 0] + 1e-9
    seg_ac = ac[:, lo:hi]
    lag = seg_ac.argmax(axis=1) + lo
    strength = seg_ac.max(axis=1) / r0
    energy = np.sqrt(r0 / frame)
    voiced = (strength > 0.45) & (energy > 0.005)
    return SR / lag[voiced]


def word_features(audio: np.ndarray, words: list[dict]) -> None:
    """Adds loudness (dB), pitch (semitones) and stretch to each word, in place."""
    total_syl = sum(syllables(w["text"]) for w in words) or 1
    total_dur = sum(max(0.05, w["end"] - w["start"]) for w in words) or 1
    syl_dur = total_dur / total_syl
    for w in words:
        a, b = int(w["start"] * SR), int(w["end"] * SR)
        seg = audio[a:max(b, a + 160)]
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if len(seg) else 0.0
        w["_db"] = 20 * np.log10(rms + 1e-6)
        f0 = _pitch_track(audio, w["start"], w["end"])
        w["_st"] = float(12 * np.log2(np.percentile(f0, 90) / 100)) if len(f0) >= 2 else None
        w["_stretch"] = (w["end"] - w["start"]) / (syllables(w["text"]) * syl_dur)


def words_from_captions(json3: dict, start: float, end: float, audio: np.ndarray) -> list[dict]:
    """Word timings from YouTube's automatic captions (json3 format).

    YouTube gives a start time for each word but no end time, so the end is found from the
    audio: the last moment with sound before the next word starts. Returns [] when the captions
    have no per-word timing (for example human-written captions), so the caller can fall back to Whisper.
    """
    raw = []
    for ev in json3.get("events", []):
        segs = ev.get("segs") or []
        if len(segs) > 1 and not any("tOffsetMs" in s for s in segs[1:]):
            return []  # phrase-level captions only
        for s in segs:
            text = s.get("utf8", "").strip()
            if not text or text.startswith("[") or text == "\n":
                continue
            t = (ev["tStartMs"] + s.get("tOffsetMs", 0)) / 1000
            if start <= t < end:
                raw.append((t - start, text))
    if len(raw) < 3:
        return []

    # 10 ms loudness frames, to find where each word's sound ends
    hop = 160
    n = len(audio) // hop
    rms = np.sqrt(np.mean(audio[:n * hop].astype(np.float64).reshape(n, hop) ** 2, axis=1))
    speech = rms[rms > np.percentile(rms, 30)]
    thr = max(np.percentile(speech, 20) * 0.5 if len(speech) else 0.01, 0.004)

    words = []
    for i, (t, text) in enumerate(raw):
        nxt = raw[i + 1][0] if i + 1 < len(raw) else min(t + 1.0, len(audio) / SR)
        a, b = int(t * SR / hop), max(int(t * SR / hop) + 1, int(nxt * SR / hop))
        loud = np.nonzero(rms[a:b] > thr)[0]
        # Captions often put a word's start inside the silence before it, which hides the pause.
        # So the word starts at its first loud frame and ends at its last one.
        s = t + max(0, loud[0] - 2) * hop / SR if len(loud) else t
        e = t + (loud[-1] + 1) * hop / SR + 0.03 if len(loud) else t + 0.15
        if len(loud) > 1:
            # The word ends at the first 0.2 s of silence after it starts; a short noise
            # (breath, audience) later in the gap must not stretch the word over the pause.
            jumps = np.nonzero(np.diff(loud) > 20)[0]
            if len(jumps):
                e = t + (loud[jumps[0]] + 1) * hop / SR + 0.03
        e = min(max(e, s + 0.08), nxt)
        words.append({"text": text, "start": round(s, 2), "end": round(e, 2)})
    return words


def _z(values: list, i: int, radius: int = 10) -> float:
    lo, hi = max(0, i - radius), min(len(values), i + radius + 1)
    ctx = [v for v in values[lo:hi] if v is not None]
    if values[i] is None or len(ctx) < 4:
        return 0.0
    sd = float(np.std(ctx)) or 1.0
    return (values[i] - float(np.mean(ctx))) / sd


def mark_emphasis(words: list[dict]) -> None:
    """emph: 0 none, 1 light, 2 strong. Only content words can be stressed."""
    db = [w["_db"] for w in words]
    st = [w["_st"] for w in words]
    stretch = [w["_stretch"] for w in words]
    for i, w in enumerate(words):
        gap_after = words[i + 1]["start"] - w["end"] if i + 1 < len(words) else 0
        score = 0.45 * _z(db, i) + 0.35 * _z(st, i) + 0.25 * _z(stretch, i)
        if gap_after >= PAUSE_MIN:
            score += 0.2  # a beat of silence after a word adds weight to it
        w["score"] = round(score, 2)
        content = norm(w["text"]) not in STOPWORDS and len(norm(w["text"])) > 1
        w["emph"] = 0 if not content else (2 if score >= 1.25 else 1 if score >= 0.75 else 0)


def _split_long(idxs: list[int], words: list[dict]) -> list[list[int]]:
    """Split a long line at its most natural point: the biggest gap, preferring commas."""
    if len(idxs) <= MAX_LINE_WORDS:
        return [idxs]
    best, best_score = None, -1.0
    for k in range(4, len(idxs) - 3):
        i = idxs[k - 1]
        gap = words[i + 1]["start"] - words[i]["end"]
        score = gap + (0.3 if words[i]["text"][-1:] in ",;:" else 0) - 0.01 * abs(k - len(idxs) / 2)
        if score > best_score:
            best, best_score = k, score
    best = best or len(idxs) // 2
    return _split_long(idxs[:best], words) + _split_long(idxs[best:], words)


def build_lines(words: list[dict]) -> list[dict]:
    raw, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        gap = words[i + 1]["start"] - w["end"] if i + 1 < len(words) else 9
        ends_sentence = w["text"][-1:] in ".?!"
        if gap >= LINE_PAUSE or (ends_sentence and len(cur) >= 3):
            raw.append(cur)
            cur = []
    if cur:
        raw.append(cur)
    lines = [part for idxs in raw for part in _split_long(idxs, words)]

    out = []
    for li, idxs in enumerate(lines):
        ws = [words[i] for i in idxs]
        # keep at most 2 strong stresses per line: the strongest ones
        strong = sorted([w for w in ws if w["emph"] == 2], key=lambda w: -w["score"])
        for w in strong[2:]:
            w["emph"] = 1
        last = idxs[-1]
        pause_after = round(words[last + 1]["start"] - words[last]["end"], 2) if last + 1 < len(words) else 0
        dur = ws[-1]["end"] - ws[0]["start"]
        dbs = [w["_db"] for w in ws]
        lo, hi = min(dbs), max(dbs)
        out.append({
            "i": li,
            "start": ws[0]["start"],
            "end": ws[-1]["end"],
            "pause_after": pause_after,
            "wpm": round(len(ws) / dur * 60) if dur > 0 else 0,
            "words": [{
                "text": w["text"], "start": w["start"], "end": w["end"], "emph": w["emph"],
                "loud": round((w["_db"] - lo) / (hi - lo), 2) if hi > lo else 0.5,
                "gap_after": round(words[j + 1]["start"] - w["end"], 2) if j + 1 < len(words) else 0,
            } for j, w in zip(idxs, ws)],
        })
    return out


def analyse(audio: np.ndarray, words: list[dict]) -> dict:
    """Full analysis of a speaker. Word times must be relative to the start of `audio`."""
    word_features(audio, words)
    mark_emphasis(words)
    lines = build_lines(words)
    gaps = [words[i + 1]["start"] - words[i]["end"] for i in range(len(words) - 1)]
    pauses = [g for g in gaps if g >= PAUSE_MIN]
    talk_time = words[-1]["end"] - words[0]["start"] if words else 0
    minutes = talk_time / 60 if talk_time else 1
    stressed = sum(1 for w in words if w["emph"] == 2)
    return {
        "lines": lines,
        "stats": {
            "duration_sec": round(talk_time, 1),
            "words": len(words),
            "wpm": round(len(words) / minutes),
            "pauses_per_min": round(len(pauses) / minutes, 1),
            "avg_pause": round(float(np.mean(pauses)), 2) if pauses else 0,
            "longest_pause": round(max(pauses), 2) if pauses else 0,
            "stresses_per_min": round(stressed / minutes, 1),
            "words_per_line": round(len(words) / len(lines), 1) if lines else 0,
        },
    }


def _quote(ln: dict, with_pause: bool = True) -> str:
    text = " ".join(w["text"].upper() if w["emph"] == 2 else w["text"] for w in ln["words"])
    if with_pause and ln["pause_after"] >= PAUSE_MIN:
        text += f" [{ln['pause_after']:.1f}s]"
    return text


def rule_guide(result: dict, name: str = "This speaker") -> dict:
    """A free style guide written from the measurements alone (no AI call).
    Same shape as the Claude guide, so the page shows either one."""
    s, lines = result["stats"], result["lines"]
    wpm, ppm, avg, spm = s["wpm"], s["pauses_per_min"], s["avg_pause"], s["stresses_per_min"]
    pace = "slow and deliberate" if wpm < 130 else "conversational" if wpm <= 165 else "fast and energetic"
    pause_word = "pauses a lot" if ppm >= 15 else "pauses now and then" if ppm >= 8 else "rarely stops"
    stress_word = "saves strong stress for a few words" if spm < 5 else "stresses words often"

    real = [ln for ln in lines if len(ln["words"]) >= 5]
    # Gaps over 4 s are usually applause or laughter, not the speaker's own pause
    long_pause = max([ln for ln in real if ln["pause_after"] <= 4], key=lambda ln: ln["pause_after"], default=None)
    stressed = sorted([ln for ln in real if any(w["emph"] == 2 for w in ln["words"])],
                      key=lambda ln: -max(w.get("loud", 0) for w in ln["words"]))
    short_after_long = [b for a, b in zip(lines, lines[1:]) if len(a["words"]) >= 9 and len(b["words"]) <= 4 and len(b["words"]) >= 2]
    by_pace = sorted(real, key=lambda ln: ln["wpm"])
    slowest = by_pace[len(by_pace) // 10] if by_pace else None        # typical slow line (10th percentile)
    fastest = by_pace[len(by_pace) * 9 // 10] if by_pace else None    # typical fast line (90th percentile)

    tips = []
    if long_pause and long_pause["pause_after"] >= 0.8:
        tips.append({"tip": f"Finish a key thought, then stop. {name} holds silences up to {long_pause['pause_after']:.1f}s.",
                     "example": _quote(long_pause)})
    if stressed:
        w = next(w["text"] for w in stressed[0]["words"] if w["emph"] == 2)
        tips.append({"tip": f'Hit one word per sentence hard, like "{w.strip(",.?!")}". Louder, a little slower, a little higher.',
                     "example": _quote(stressed[0])})
    if short_after_long:
        tips.append({"tip": "After a long sentence, land a very short one. It resets attention.",
                     "example": _quote(short_after_long[0])})
    if slowest and fastest and fastest["wpm"] > slowest["wpm"] * 1.25:
        pct = round((1 - slowest["wpm"] / fastest["wpm"]) * 100)
        tips.append({"tip": f"Change speed on purpose: the slower lines are about {pct}% slower than the fast ones. Slow down for the line that matters.",
                     "example": _quote(slowest)})
    tips.append({"tip": f"Match the overall pace: about {wpm} words per minute, {pace}.",
                 "example": _quote(real[len(real) // 2]) if real else ""})

    picks = [ln["i"] for ln in lines if 5 <= len(ln["words"]) <= 12 and any(w["emph"] for w in ln["words"])]
    step = max(1, len(picks) // 5)
    return {
        "summary": f"{name} speaks at a {pace} {wpm} words per minute, {pause_word} (about {ppm} times a minute) "
                   f"and {stress_word} (about {spm} strong stresses a minute).",
        "rhythm": f"Lines are short, about {s['words_per_line']} words each. Inside a line the speed changes by about "
                  f"{round((1 - slowest['wpm'] / fastest['wpm']) * 100) if slowest and fastest else 0}% between the slower and faster lines, "
                  "so important ideas get more time than the story around them.",
        "pauses": f"Pauses average {avg}s. The longest real pause is about {long_pause['pause_after'] if long_pause else 0:.1f}s. "
                  + (f'Example: "{_quote(long_pause)}".' if long_pause else ""),
        "emphasis": f"About {spm} strong stresses a minute. "
                    + (f'Example: "{_quote(stressed[0])}".' if stressed else "Stress is gentle and even."),
        "tips": tips[:5],
        "practice_lines": picks[::step][:5],
        "kind": "rules",
    }


def compare(target_lines: list[dict], audio: np.ndarray, user_words: list[dict]) -> dict:
    """Compare a learner's attempt with the speaker's lines: words, stresses, pauses, pace."""
    target = [w for ln in target_lines for w in ln["words"]]
    # pause after the last word of each line counts too (except the final line)
    for ln in target_lines[:-1]:
        ln["words"][-1]["gap_after"] = ln["pause_after"]
    if target:
        target[-1] = {**target[-1], "gap_after": 0}

    if user_words:
        word_features(audio, user_words)
        mark_emphasis(user_words)
    t_norm = [norm(w["text"]) for w in target]
    u_norm = [norm(w["text"]) for w in user_words]
    match = {}
    for block in SequenceMatcher(None, t_norm, u_norm, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            match[block.a + k] = block.b + k

    tokens, tips = [], []
    stress_total = stress_hit = pause_total = pause_hit = 0
    for ti, w in enumerate(target):
        ui = match.get(ti)
        u = user_words[ui] if ui is not None else None
        u_gap = (user_words[ui + 1]["start"] - u["end"]) if (u and ui + 1 < len(user_words)) else 0
        tok = {"text": w["text"], "emph": w["emph"], "said": u is not None,
               "your_emph": u["emph"] if u else 0, "gap": w["gap_after"], "your_gap": round(u_gap, 2)}
        if w["emph"] >= 1:
            stress_total += 1
            if u and u["emph"] >= 1:
                stress_hit += 1
            elif u:
                tips.append(f'Stress "{w["text"].strip(",.?!")}" more: a bit louder, a bit slower, higher pitch.')
        if w["gap_after"] >= PAUSE_MIN:
            pause_total += 1
            if u_gap >= PAUSE_MIN * 0.8:
                pause_hit += 1
            elif u:
                tips.append(f'Pause after "{w["text"].strip(",.?!")}" for about {w["gap_after"]:.1f}s, like the speaker.')
        tokens.append(tok)

    said = sum(1 for t in tokens if t["said"])
    t_dur = target[-1]["end"] - target[0]["start"] if target else 0
    u_dur = user_words[-1]["end"] - user_words[0]["start"] if len(user_words) > 1 else 0
    t_wpm = len(target) / t_dur * 60 if t_dur else 0
    u_wpm = len(user_words) / u_dur * 60 if u_dur else 0
    pace = u_wpm / t_wpm if t_wpm else 0
    if pace > 1.15:
        tips.append(f"You were {round((pace - 1) * 100)}% faster than the speaker. Slow down and let words land.")
    elif 0 < pace < 0.85:
        tips.append(f"You were {round((1 - pace) * 100)}% slower than the speaker. Keep the energy moving.")
    if said < len(target) * 0.8:
        tips.insert(0, "Some words were missed. Say the full line, then work on stress and pauses.")

    words_pct = said / len(target) if target else 0
    stress_pct = stress_hit / stress_total if stress_total else 1
    pause_pct = pause_hit / pause_total if pause_total else 1
    pace_pct = max(0.0, 1 - abs(1 - pace)) if pace else 0
    score = round(100 * (0.30 * words_pct + 0.35 * stress_pct + 0.25 * pause_pct + 0.10 * pace_pct))
    return {
        "score": score,
        "tokens": tokens,
        "words": {"said": said, "total": len(target)},
        "stress": {"hit": stress_hit, "total": stress_total},
        "pauses": {"hit": pause_hit, "total": pause_total},
        "pace": {"yours": round(u_wpm), "speaker": round(t_wpm)},
        "tips": tips[:5] or ["Very close to the speaker. Try the next line."],
        "you_said": " ".join(w["text"] for w in user_words),
    }
