"""Better Yapper: local server.

Flow: browser records audio -> /api/analyze
  1. faster-whisper transcribes on this machine with word timestamps
  2. Python finds filler words and pauses (deterministic, no AI guessing)
  3. Claude writes a clean version, a storytelling version and coaching tips
  4. Session is saved to data/sessions.json so the next session can show progress
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import anthropic
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import accounts

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
SESSIONS_FILE = DATA / "sessions.json"

# BY_PUBLIC=1 when the site is open to the public. It turns off the personal-only features
# (the camera practice page, Claude through your own Claude Code login) and sets secure cookies.
PUBLIC = os.environ.get("BY_PUBLIC") == "1"
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small.en")  # tiny.en / base.en / small.en / medium.en
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
PAUSE_SEC = 0.7        # gap counted as a pause
LONG_PAUSE_SEC = 1.5   # gap counted as a long pause

# Single-word fillers always count. "Soft" fillers only count in filler-like spots.
FILLERS = {"um", "umm", "uh", "uhh", "uhm", "er", "erm", "ah", "hmm", "mm"}
SOFT_FILLERS = {"like", "basically", "actually", "literally", "so", "right", "okay", "well", "just"}
PHRASE_FILLERS = ["you know", "i mean", "kind of", "sort of", "you see", "or something", "and stuff"]

# Tells Whisper to keep disfluencies instead of cleaning them away.
WHISPER_PROMPT = "Umm, so, uh, I was like, you know, basically... Hmm, I mean, uh, okay."

_whisper = None


def whisper():
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return _whisper


def norm(w: str) -> str:
    return re.sub(r"[^a-z']", "", w.lower())


def load_audio(path: str):
    """Decode any browser recording to 16 kHz mono float32 with the system ffmpeg."""
    import numpy as np
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(out, dtype=np.float32)


def transcribe(path_or_audio, prompt: str | None = WHISPER_PROMPT, on_progress=None) -> list[dict]:
    audio = load_audio(path_or_audio) if isinstance(path_or_audio, str) else path_or_audio
    segments, _ = whisper().transcribe(
        audio,
        language="en",
        word_timestamps=True,
        initial_prompt=prompt,
        vad_filter=False,  # keep silences so pauses are measured honestly
        condition_on_previous_text=False,
    )
    words = []
    for seg in segments:
        if on_progress:
            on_progress(seg.end)
        for w in seg.words or []:
            text = w.word.strip()
            if text:
                words.append({"text": text, "start": round(w.start, 2), "end": round(w.end, 2)})
    return words


def analyze_words(words: list[dict]) -> dict:
    n = len(words)
    tags = [None] * n  # "filler" | None
    normed = [norm(w["text"]) for w in words]

    for i, w in enumerate(normed):
        if w in FILLERS:
            tags[i] = "filler"
    for phrase in PHRASE_FILLERS:
        parts = phrase.split()
        for i in range(n - len(parts) + 1):
            if normed[i:i + len(parts)] == parts:
                for j in range(i, i + len(parts)):
                    tags[j] = "filler"
    for i, w in enumerate(normed):
        if w in SOFT_FILLERS and tags[i] is None:
            prev_text = words[i - 1]["text"] if i else "."
            sentence_start = i == 0 or prev_text[-1:] in ".?!,"
            followed_by_comma = words[i]["text"].endswith(",")
            gap_before = i > 0 and words[i]["start"] - words[i - 1]["end"] >= PAUSE_SEC
            # "like" as a verb ("I like it") or "so" as "so good" stay normal words
            if sentence_start and w in {"so", "well", "okay", "right", "basically", "actually"}:
                tags[i] = "filler"
            elif followed_by_comma or gap_before:
                tags[i] = "filler"
            elif w in {"basically", "literally"}:
                tags[i] = "filler"

    tokens, pauses = [], []
    for i, w in enumerate(words):
        if i > 0:
            gap = round(w["start"] - words[i - 1]["end"], 2)
            if gap >= PAUSE_SEC:
                kind = "long" if gap >= LONG_PAUSE_SEC else "short"
                pauses.append({"at": words[i - 1]["end"], "duration": gap, "kind": kind,
                               "before_word": w["text"]})
                tokens.append({"type": "pause", "duration": gap, "kind": kind})
        tokens.append({"type": "word", "text": w["text"], "start": w["start"], "filler": tags[i] == "filler"})

    filler_counts: dict[str, int] = {}
    i = 0
    while i < n:
        if tags[i] == "filler":
            matched = False
            for phrase in PHRASE_FILLERS:
                parts = phrase.split()
                if normed[i:i + len(parts)] == parts:
                    filler_counts[phrase] = filler_counts.get(phrase, 0) + 1
                    i += len(parts)
                    matched = True
                    break
            if not matched:
                filler_counts[normed[i]] = filler_counts.get(normed[i], 0) + 1
                i += 1
        else:
            i += 1

    duration = words[-1]["end"] - words[0]["start"] if words else 0
    real_words = sum(1 for t in tags if t is None)
    total_fillers = sum(filler_counts.values())
    return {
        "tokens": tokens,
        "pauses": pauses,
        "stats": {
            "duration_sec": round(duration, 1),
            "words": n,
            "wpm": round(n / duration * 60) if duration > 0 else 0,
            "fillers_total": total_fillers,
            "fillers_per_min": round(total_fillers / duration * 60, 1) if duration > 0 else 0,
            "filler_counts": dict(sorted(filler_counts.items(), key=lambda kv: -kv[1])),
            "pauses_total": len(pauses),
            "long_pauses": sum(1 for p in pauses if p["kind"] == "long"),
            "content_words": real_words,
        },
    }


def marked_transcript(tokens: list[dict]) -> str:
    out = []
    for t in tokens:
        if t["type"] == "pause":
            out.append(f"[pause {t['duration']}s]")
        elif t["filler"]:
            out.append(f"<<{t['text']}>>")
        else:
            out.append(t["text"])
    return " ".join(out)


COACH_SYSTEM = """You are a warm, direct speaking and storytelling coach.
The user practises speaking on camera to reduce filler words and tell better stories.
You receive a transcript where filler words are marked <<like this>> and pauses as [pause Ns],
plus measured stats and stats from earlier sessions.

Rules:
- Keep the speaker's own meaning, facts and voice. Never invent events or details they did not say.
- clean_version: what they said, with fillers, false starts and repetition removed. Same order, same content.
- story_version: the same content told as a story: a hook in the first line, a clear moment of tension
  or change, concrete detail they already gave, and a short ending line. Keep it speakable out loud,
  at most about 1.3x the length of the clean version.
- Short pauses before an important point are good; say so. Pauses mid-sentence or followed by fillers are not.
- habits: the 2-4 most important patterns, each with a quote from the transcript and a concrete fix.
- rewrites: 3-5 of their actual sentences, before and after.
- next_drill: one specific exercise for the next session.
- progress_note: compare with earlier sessions using the numbers given. If there are none, say this is the baseline.
Use simple English. Be specific, not generic."""

COACH_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "description": "Overall 1-10 clarity score"},
        "summary": {"type": "string"},
        "clean_version": {"type": "string"},
        "story_version": {"type": "string"},
        "habits": {"type": "array", "items": {
            "type": "object",
            "properties": {"habit": {"type": "string"}, "example": {"type": "string"}, "fix": {"type": "string"}},
            "required": ["habit", "example", "fix"], "additionalProperties": False}},
        "rewrites": {"type": "array", "items": {
            "type": "object",
            "properties": {"before": {"type": "string"}, "after": {"type": "string"}},
            "required": ["before", "after"], "additionalProperties": False}},
        "pause_feedback": {"type": "string"},
        "next_drill": {"type": "string"},
        "progress_note": {"type": "string"},
    },
    "required": ["score", "summary", "clean_version", "story_version", "habits", "rewrites",
                 "pause_feedback", "next_drill", "progress_note"],
    "additionalProperties": False,
}

_client = None


def claude():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def coach_backend() -> str:
    """'api' when an API key is set, else 'claude-code' (uses your Claude Pro/Max login).
    Force one with COACH_BACKEND=api or COACH_BACKEND=claude-code."""
    forced = os.environ.get("COACH_BACKEND")
    if forced in ("api", "claude-code") and not (PUBLIC and forced == "claude-code"):
        return forced
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "api"
    # A personal Claude subscription must not power a public website
    return "claude-code" if (shutil.which("claude") and not PUBLIC) else "api"


def guide_mode() -> str:
    """'claude' when Claude can be used here, otherwise the free rule-based guide."""
    if os.environ.get("GUIDE_MODE") in ("claude", "rules"):
        return os.environ["GUIDE_MODE"]
    if os.environ.get("ANTHROPIC_API_KEY") or coach_backend() == "claude-code":
        return "claude"
    return "rules"


def claude_code_json(system: str, user: str, schema: dict) -> dict:
    """Run Claude Code headless with no tools, so it only writes JSON matching the schema."""
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}  # use the subscription login
    cmd = ["claude", "-p", "--output-format", "json",
           "--json-schema", json.dumps(schema),
           "--system-prompt", system,
           "--model", CLAUDE_MODEL, "--effort", "medium",
           "--tools", "", "--no-session-persistence", "--strict-mcp-config", "--setting-sources", ""]
    try:
        proc = subprocess.run(cmd, input=user, capture_output=True, text=True, env=env, timeout=300)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Claude Code took longer than 5 minutes. Try a shorter recording.")
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        msg = (proc.stderr or proc.stdout).strip()[-400:]
        raise HTTPException(502, f"Claude Code failed: {msg or 'no output'}. Run 'claude' once in a terminal to check you are logged in.")
    if out.get("is_error") or not out.get("structured_output"):
        msg = out.get("result") or out.get("subtype") or "unknown error"
        raise HTTPException(502, f"Claude Code error: {msg}")
    return out["structured_output"]


def coach(transcript: str, stats: dict, topic: str, history: list[dict]) -> dict:
    past = [{"date": h["date"], "topic": h.get("topic", ""), **{k: h["stats"][k] for k in
             ("fillers_per_min", "wpm", "long_pauses", "duration_sec")}, "score": h.get("coach", {}).get("score")}
            for h in history[-5:]]
    stats_for_model = {k: v for k, v in stats.items() if k != "content_words"}
    user = (f"Topic (optional): {topic or 'not given'}\n\n"
            f"Measured stats this session:\n{json.dumps(stats_for_model)}\n\n"
            f"Earlier sessions (oldest first):\n{json.dumps(past) if past else 'none'}\n\n"
            f"Marked transcript:\n{transcript}")
    return claude_json(COACH_SYSTEM, user, COACH_SCHEMA)


def claude_json(system: str, user: str, schema: dict) -> dict:
    """One structured Claude call, through the API key or Claude Code (see coach_backend)."""
    if coach_backend() == "claude-code":
        return claude_code_json(system, user, schema)
    response = claude().beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise HTTPException(502, "Claude declined to coach this transcript.")
    if response.stop_reason == "max_tokens":
        raise HTTPException(502, "Claude's answer was cut off (max_tokens). Try a shorter recording.")
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


def load_sessions() -> list[dict]:
    if SESSIONS_FILE.exists():
        return json.loads(SESSIONS_FILE.read_text())
    return []


def save_sessions(sessions: list[dict]) -> None:
    SESSIONS_FILE.write_text(json.dumps(sessions, indent=1))


app = FastAPI()


@app.get("/")
def index():
    # The speaker page is the home page for now; the camera practice page is hidden at /practise.
    return FileResponse(ROOT / "static" / "speaker.html")


def personal_only():
    if PUBLIC:
        raise HTTPException(404, "Not found.")


@app.middleware("http")
async def hide_personal_pages(request: Request, call_next):
    # In public mode the personal camera page and its Claude-powered endpoints do not exist
    if PUBLIC and request.url.path in ("/practise", "/api/analyze", "/api/sessions"):
        from fastapi.responses import JSONResponse
        return JSONResponse({"detail": "Not found."}, status_code=404)
    return await call_next(request)


@app.get("/practise")
def practise_page():
    personal_only()
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/sessions")
def sessions():
    personal_only()
    return load_sessions()


CONTACT_EMAIL = os.environ.get("BY_CONTACT_EMAIL", "hello@example.com (set BY_CONTACT_EMAIL)")


def legal_page(name: str):
    from fastapi.responses import HTMLResponse
    html = (ROOT / "static" / "legal" / f"{name}.html").read_text()
    return HTMLResponse(html.replace("{{CONTACT}}", f'<a href="mailto:{CONTACT_EMAIL.split()[0]}">{CONTACT_EMAIL}</a>'))


for _page in ("terms", "privacy", "refund", "pricing"):
    app.add_api_route(f"/{_page}", (lambda name=_page: legal_page(name)), methods=["GET"])


# ---------------------------------------------------------------- accounts

def current_user(request: Request) -> dict | None:
    return accounts.get_user(accounts.read_token(request.cookies.get(accounts.COOKIE)))


def require_user(request: Request) -> dict:
    user = current_user(request)
    if not user:
        raise HTTPException(401, {"code": "login", "message": "Create a free account to do this."})
    return user


def check_limit(user: dict, kind: str) -> None:
    limit = accounts.limit_for(user, kind)
    if limit is not None and accounts.used_today(user["id"], kind) >= limit:
        what = "practice tries" if kind == "tries" else "new talks"
        raise HTTPException(402, {"code": "limit", "message": f"You have used today's {limit} free {what}. "
                                  "Go Pro for unlimited, or come back tomorrow."})


def set_login(response: Response, user: dict) -> None:
    response.set_cookie(accounts.COOKIE, accounts.make_token(user["id"]), max_age=accounts.SESSION_DAYS * 86400,
                        httponly=True, samesite="lax", secure=PUBLIC)


@app.get("/api/me")
def me(request: Request):
    return {"user": accounts.public_user(current_user(request)), "paddle": accounts.paddle_config(),
            "limits": {"tries": accounts.FREE_TRIES_PER_DAY, "talks": accounts.FREE_TALKS_PER_DAY}}


@app.post("/api/auth/signup")
def signup(body: dict, response: Response):
    try:
        user = accounts.create_user(body.get("email", ""), body.get("password", ""))
    except ValueError as e:
        raise HTTPException(400, str(e))
    set_login(response, user)
    return {"user": accounts.public_user(user)}


@app.post("/api/auth/login")
def do_login(body: dict, response: Response):
    try:
        user = accounts.login(body.get("email", ""), body.get("password", ""))
    except ValueError as e:
        raise HTTPException(400, str(e))
    set_login(response, user)
    return {"user": accounts.public_user(user)}


@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie(accounts.COOKIE)
    return {"ok": True}


@app.post("/api/paddle/webhook")
async def paddle_webhook(request: Request):
    raw = await request.body()
    if not accounts.verify_paddle_signature(raw, request.headers.get("paddle-signature")):
        raise HTTPException(401, "Bad signature.")
    result = accounts.apply_paddle_event(json.loads(raw))
    print(f"[paddle] {result}", flush=True)
    return {"ok": True}


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...), topic: str = Form(""), browser_transcript: str = Form("")):
    personal_only()
    data = await audio.read()
    if len(data) < 2000:
        raise HTTPException(400, "Recording is empty or too short.")
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        words = transcribe(path)
    finally:
        os.unlink(path)
    if not words:
        raise HTTPException(400, "No speech found. Check your microphone.")

    result = analyze_words(words)
    history = load_sessions()
    transcript = marked_transcript(result["tokens"])
    try:
        coaching = coach(transcript, result["stats"], topic, history)
    except anthropic.AuthenticationError:
        raise HTTPException(401, "No valid Anthropic API key. Set ANTHROPIC_API_KEY and restart.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Claude rate limit hit. Wait a minute and try again.")
    except anthropic.APIStatusError as e:
        raise HTTPException(502, f"Claude API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Could not reach the Claude API. Check your internet.")
    except (anthropic.AnthropicError, TypeError) as e:  # no API key configured raises TypeError
        if isinstance(e, TypeError) and "authentication" not in str(e):
            raise
        raise HTTPException(401, "No Anthropic API key found. Run: export ANTHROPIC_API_KEY=sk-ant-... and restart the server.")

    session = {
        "id": uuid.uuid4().hex[:8],
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "topic": topic,
        "stats": result["stats"],
        "tokens": result["tokens"],
        "pauses": result["pauses"],
        "coach": coaching,
    }
    history.append(session)
    save_sessions(history)
    return session


# ---------------------------------------------------------------- Learn from a speaker

SPEAKERS = DATA / "speakers"
SPEAKERS.mkdir(exist_ok=True)
MAX_CLIP_SEC = 20 * 60
DEFAULT_CLIP_SEC = 10 * 60
JOBS: dict[str, dict] = {}

GUIDE_SYSTEM = """You are a public speaking coach. A learner wants to copy how a famous speaker talks.
You get measured numbers about the speaker's delivery and the transcript split into subtitle lines.
In the transcript, STRONGLY stressed words are in CAPITALS, lightly stressed words are *starred*,
and pauses are shown as [0.8s]. These marks come from the audio (loudness, pitch, word length).

Write a short, practical guide in simple English:
- summary: 2 sentences on what makes this speaker's delivery work.
- rhythm: how they pace sentences (use the words-per-minute and line numbers given).
- pauses: where and how long they pause, with 1-2 quoted examples from the transcript.
- emphasis: which kinds of words they stress, with 1-2 quoted examples.
- tips: 3-5 concrete things the learner should copy, each with an example line from the transcript.
- practice_lines: the indexes (the number before each line) of 5 lines that best show this style and are good to practise.
Only quote words that appear in the transcript. Do not invent facts about the speaker."""

GUIDE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"}, "rhythm": {"type": "string"},
        "pauses": {"type": "string"}, "emphasis": {"type": "string"},
        "tips": {"type": "array", "items": {"type": "object", "properties": {
            "tip": {"type": "string"}, "example": {"type": "string"}},
            "required": ["tip", "example"], "additionalProperties": False}},
        "practice_lines": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["summary", "rhythm", "pauses", "emphasis", "tips", "practice_lines"],
    "additionalProperties": False,
}


def parse_time(t) -> float | None:
    if t in (None, ""):
        return None
    parts = [float(p) for p in str(t).strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def youtube_id(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def ytdlp(*args) -> subprocess.CompletedProcess:
    import sys
    return subprocess.run([sys.executable, "-m", "yt_dlp", "--js-runtimes", "node", "--no-playlist", *args],
                          capture_output=True, text=True, timeout=900)


def marked_lines(lines: list[dict]) -> str:
    out = []
    for ln in lines:
        words = " ".join(w["text"].upper() if w["emph"] == 2 else f"*{w['text']}*" if w["emph"] == 1 else w["text"]
                         for w in ln["words"])
        pause = f" [{ln['pause_after']:.1f}s]" if ln["pause_after"] >= 0.3 else ""
        out.append(f"{ln['i']}: {words}{pause}")
    return "\n".join(out)


def fetch_youtube(job: dict, url: str, tmp: str) -> tuple[dict, Path, dict | None]:
    """One yt-dlp call: video info, the audio track and YouTube's automatic captions.
    Retries with other audio formats because YouTube sometimes answers HTTP 403."""
    err = "unknown error"
    for attempt, fmt in enumerate(["bestaudio", "140", "bestaudio*"]):
        job["step"] = "Getting the video and its captions" + (f" (try {attempt + 1})" if attempt else "")
        dl = ytdlp("-q", "-f", fmt, "--write-info-json", "--write-auto-subs", "--sub-langs", "en-orig,en",
                   "--sub-format", "json3", "-o", f"{tmp}/a.%(ext)s", url)
        audio = [f for f in Path(tmp).glob("a.*") if f.suffix not in (".json", ".json3", ".part")]
        info_file = Path(tmp) / "a.info.json"
        if dl.returncode == 0 and audio and info_file.exists():
            info = json.loads(info_file.read_text())
            caps = None
            for lang in ("en-orig", "en"):  # en-orig is the original speech recognition, with word timing
                f = Path(tmp) / f"a.{lang}.json3"
                if f.exists():
                    caps = json.loads(f.read_text())
                    break
            return info, audio[0], caps
        err = (dl.stderr.strip().splitlines() or ["unknown error"])[-1]
        for f in Path(tmp).glob("a.*"):
            f.unlink()
        time.sleep(2)
    raise RuntimeError(f"Could not get this video from YouTube after 3 tries: {err}")


def write_guide(job: dict, result: dict, cached: Path) -> None:
    """The style guide runs after the analysis is shown, so the page never waits for it.
    Claude writes it when allowed here; otherwise a free guide is made from the measurements."""
    import speaker
    if guide_mode() == "rules":
        result["guide"] = speaker.rule_guide(result, "This speaker")
        result["guide_pending"] = False
        cached.write_text(json.dumps(result))
        return
    user = (f"Speaker video: {result['title']} ({result['channel']})\nMeasured delivery: {json.dumps(result['stats'])}\n\n"
            f"Transcript lines:\n{marked_lines(result['lines'])}")
    try:
        result["guide"] = claude_json(GUIDE_SYSTEM, user, GUIDE_SCHEMA)
    except Exception as e:
        result["guide_error"] = getattr(e, "detail", None) or str(e)
    result["guide_pending"] = False
    cached.write_text(json.dumps(result))


def speaker_job(job: dict, url: str, start: float | None, end: float | None, charged_user: int | None = None) -> None:
    import threading
    import speaker
    try:
        vid = youtube_id(url)
        start = max(0.0, start or 0.0)
        # A part loaded before opens at once
        for f in SPEAKERS.glob(f"{vid}_{int(start)}_*.json"):
            if end is None or f.stem.endswith(f"_{int(end)}"):
                job.update(status="done", result=json.loads(f.read_text()))
                return

        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            info, audio_file, caps = fetch_youtube(job, url, tmp)
            duration = float(info.get("duration") or 0)
            end = min(end or (start + DEFAULT_CLIP_SEC), duration or 1e9, start + MAX_CLIP_SEC)
            if end <= start:
                raise RuntimeError("The end time must be after the start time.")
            job["step"] = "Reading the audio"
            # Cut here, not in yt-dlp: its section download snaps to keyframes and shifted timings by ~5 s.
            audio = load_audio(str(audio_file))[int(start * 16000):int(end * 16000)]
        if len(audio) < 16000:
            raise RuntimeError("That part of the video is empty. Check the from and to times.")

        # Fast path: YouTube's own captions give each word's start; the audio gives the rest.
        words = speaker.words_from_captions(caps, start, end, audio) if caps else []
        source = "youtube captions"
        if not words:
            source = "whisper"
            clip = len(audio) / 16000
            job["step"] = "No YouTube captions, transcribing on this computer (slower)"
            job["eta"] = round(clip * 0.5)  # small.en on this CPU runs at about half real-time

            def progress(t):
                job["progress"] = min(0.99, t / clip)
                job["step"] = f"Transcribing on this computer ({int(t // 60)}:{int(t % 60):02d} of {int(clip // 60)}:{int(clip % 60):02d})"

            words = transcribe(audio, prompt=None, on_progress=progress)
        if not words:
            raise RuntimeError("No speech found in this part of the video.")

        job["step"] = "Measuring pauses and stress"
        result = speaker.analyse(audio, words)
        for ln in result["lines"]:  # shift to the video's own timeline so subtitles sync with the player
            ln["start"] = round(ln["start"] + start, 2)
            ln["end"] = round(ln["end"] + start, 2)
            for w in ln["words"]:
                w["start"] = round(w["start"] + start, 2)
                w["end"] = round(w["end"] + start, 2)

        key = f"{info['id']}_{int(start)}_{int(end)}"
        cached = SPEAKERS / f"{key}.json"
        result.update(key=key, video_id=info["id"], title=info.get("title", ""), channel=info.get("channel") or info.get("uploader", ""),
                      url=url, start=start, end=end, created=time.strftime("%Y-%m-%d %H:%M"), source=source,
                      seconds_taken=round(time.time() - t0, 1), guide=None, guide_error=None, guide_pending=True)
        cached.write_text(json.dumps(result))
        job.update(status="done", result=result)
        threading.Thread(target=write_guide, args=(job, result, cached), daemon=True).start()
    except Exception as e:
        job.update(status="error", error=str(e))
        if charged_user:
            accounts.remove_usage(charged_user, "talks")  # a failed talk does not use up the free limit


@app.get("/speaker")
def speaker_page():
    return FileResponse(ROOT / "static" / "speaker.html")


@app.post("/api/speaker/load")
def speaker_load(body: dict, request: Request):
    url = (body.get("url") or "").strip()
    vid = youtube_id(url)
    if not vid:
        raise HTTPException(400, "That does not look like a YouTube link.")
    try:
        start, end = parse_time(body.get("start")), parse_time(body.get("end"))
    except ValueError:
        raise HTTPException(400, "Use times like 1:30 or 90.")
    # Talks already analysed are free for everyone; a new one needs an account and counts toward the daily limit
    s0 = int(max(0.0, start or 0.0))
    cached = [f for f in SPEAKERS.glob(f"{vid}_{s0}_*.json") if end is None or f.stem.endswith(f"_{int(end)}")]
    charged = None
    if not cached:
        user = require_user(request)
        check_limit(user, "talks")
        accounts.add_usage(user["id"], "talks")
        charged = user["id"]
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"status": "running", "step": "Starting", "progress": 0}
    import threading
    threading.Thread(target=speaker_job, args=(JOBS[job_id], url, start, end, charged), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/speaker/job/{job_id}")
def speaker_job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown job. The server may have restarted; load the video again.")
    return JOBS[job_id]


@app.get("/api/speakers")
def speakers_list():
    items = []
    for f in sorted(SPEAKERS.glob("*.json"), key=lambda p: -p.stat().st_mtime):
        d = json.loads(f.read_text())
        items.append({k: d.get(k) for k in ("key", "title", "channel", "video_id", "start", "end", "created")})
    return items


@app.get("/api/speaker/{key}")
def speaker_get(key: str):
    f = SPEAKERS / f"{Path(key).name}.json"
    if not f.exists():
        raise HTTPException(404, "Not found.")
    return json.loads(f.read_text())


@app.post("/api/speaker/{key}/shadow")
async def speaker_shadow(key: str, request: Request, audio: UploadFile = File(...), line_from: int = Form(...), line_to: int = Form(...)):
    import copy
    import speaker
    user = require_user(request)
    check_limit(user, "tries")
    data = speaker_get(key)
    lines = copy.deepcopy(data["lines"][line_from:line_to + 1])
    if not lines:
        raise HTTPException(400, "Pick a line first.")
    raw = await audio.read()
    if len(raw) < 2000:
        raise HTTPException(400, "Recording is empty or too short.")
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        f.write(raw)
        path = f.name
    try:
        user_audio = load_audio(path)
    finally:
        os.unlink(path)
    if len(user_audio) > 16000 * 120:
        raise HTTPException(400, "Keep a try under 2 minutes.")
    words = transcribe(user_audio, prompt=None)
    if not words:
        raise HTTPException(400, "No speech found. Check your microphone.")
    accounts.add_usage(user["id"], "tries")
    result = speaker.compare(lines, user_audio, words)
    result["me"] = accounts.public_user(accounts.get_user(user["id"]))
    return result


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("BY_HOST", "127.0.0.1"), port=int(os.environ.get("BY_PORT", "8765")))
