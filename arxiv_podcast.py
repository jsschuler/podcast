#!/usr/bin/env python3
"""Convert an arxiv paper into a voiced Alice-and-Bob dialogue podcast (MP4)."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import arxiv
import openai
import pydub.utils
from pydub import AudioSegment


# ---------------------------------------------------------------------------
# Step 1 — Fetch Paper
# ---------------------------------------------------------------------------

def fetch_paper(arxiv_id: str) -> dict:
    """Fetch paper metadata and download PDF. Returns dict with title, authors, abstract, pdf_path."""
    # Strip full URL if given
    arxiv_id = re.sub(r"https?://arxiv\.org/abs/", "", arxiv_id).strip()

    try:
        search = arxiv.Search(id_list=[arxiv_id])
        results = list(search.results())
    except Exception as e:
        print(f"Error fetching arxiv paper '{arxiv_id}': {e}", file=sys.stderr)
        sys.exit(1)

    if not results:
        print(f"No paper found for arxiv ID: {arxiv_id}")
        sys.exit(1)

    paper = results[0]

    _, pdf_path = tempfile.mkstemp(suffix=".pdf")
    try:
        paper.download_pdf(filename=pdf_path)
    except Exception as e:
        print(f"Warning: could not download PDF ({e}). Will fall back to abstract.", file=sys.stderr)
        pdf_path = None

    return {
        "title": paper.title,
        "authors": ", ".join(a.name for a in paper.authors),
        "abstract": paper.summary,
        "pdf_path": pdf_path,
    }


# ---------------------------------------------------------------------------
# Step 2 — Summarize
# ---------------------------------------------------------------------------

def summarize_paper(client: openai.OpenAI, paper: dict, conversation_length: int) -> str:
    """Summarize the paper using the PDF (or abstract fallback)."""
    title = paper["title"]
    authors = paper["authors"]
    abstract = paper["abstract"]
    pdf_path = paper.get("pdf_path")

    max_tokens = min(300 + 80 * max(0, conversation_length - 4), 8000)

    system_prompt = (
        "You are a scientific summarizer. Produce a technical but accessible summary of the "
        "provided research paper. The summary should be rich enough to support a podcast "
        f"conversation of approximately {conversation_length} speaker turns. Cover the main "
        "contributions, methods, results, and implications."
    )

    file_id = None
    use_file = False

    if pdf_path and os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 0:
        try:
            with open(pdf_path, "rb") as f:
                file_obj = client.files.create(file=f, purpose="assistants")
            file_id = file_obj.id
            use_file = True
        except Exception as e:
            print(f"Warning: PDF upload failed ({e}). Falling back to abstract.", file=sys.stderr)

    try:
        if use_file and file_id:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Title: {title}\nAuthors: {authors}\n\nPlease summarize this paper."},
                    {"type": "file", "file": {"file_id": file_id}},
                ]},
            ]
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": (
                    f"Title: {title}\nAuthors: {authors}\n\nAbstract:\n{abstract}\n\n"
                    "Please summarize this paper based on the abstract."
                )},
            ]

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content.strip()
    finally:
        if file_id:
            try:
                client.files.delete(file_id)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Step 3 — Generate Dialogue
# ---------------------------------------------------------------------------

def generate_dialogue(client: openai.OpenAI, summary: str, conversation_length: int) -> list[dict]:
    """Generate Alice-and-Bob dialogue from the summary. Returns list of {speaker, text} dicts."""
    system_prompt = (
        f"You are a podcast script writer. Produce exactly {conversation_length} speaker turns "
        "alternating between Alice and Bob. Alice speaks first. Each turn is one paragraph of "
        "natural spoken English — use contractions, questions, and reactions. Alice is curious "
        "and asks probing questions; Bob explains clearly with enthusiasm. Do not use bullet "
        "points or headers inside the script.\n\n"
        "Return a JSON object with this schema:\n"
        '{"dialogue": [{"speaker": "Alice"|"Bob", "text": "..."}]}'
    )

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Here is the paper summary:\n\n{summary}"},
        ],
        response_format={"type": "json_object"},
        max_tokens=12000,
    )

    raw = response.choices[0].message.content.strip()
    try:
        data = json.loads(raw)
        dialogue = data["dialogue"]
    except (json.JSONDecodeError, KeyError) as e:
        raise ValueError(f"Failed to parse dialogue JSON: {e}\nRaw response:\n{raw}")

    if len(dialogue) < 2:
        raise ValueError(f"Dialogue has fewer than 2 turns. Got: {dialogue}")

    return dialogue


# ---------------------------------------------------------------------------
# Step 4 — Synthesize Voices
# ---------------------------------------------------------------------------

VOICE_MAP = {
    "Alice": "shimmer",
    "Bob": "onyx",
}


def synthesize_turn(client: openai.OpenAI, speaker: str, text: str, out_path: str | None = None) -> str:
    """Synthesize a single dialogue turn. Returns path to MP3 file."""
    voice = VOICE_MAP.get(speaker, "onyx")
    response = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text,
        response_format="mp3",
    )
    if out_path is None:
        fd, out_path = tempfile.mkstemp(suffix=".mp3")
        os.close(fd)
    response.stream_to_file(out_path)
    return out_path


def synthesize_all(
    client: openai.OpenAI,
    dialogue: list[dict],
    audio_dir: str | None = None,
) -> list[tuple[str, str]]:
    """Synthesize all turns. Returns ordered list of (speaker, audio_path) tuples.

    If audio_dir is given, saves MP3s there as NNN_Speaker.mp3 and writes
    a manifest.json. Files are NOT temp — caller must not delete them.
    """
    if audio_dir:
        os.makedirs(audio_dir, exist_ok=True)

    results = []
    for i, turn in enumerate(dialogue):
        speaker = turn["speaker"]
        text = turn["text"]
        print(f"  Synthesizing turn {i + 1}/{len(dialogue)}: {speaker}...", flush=True)
        if audio_dir:
            out_path = os.path.join(audio_dir, f"{i:03d}_{speaker}.mp3")
        else:
            out_path = None
        path = synthesize_turn(client, speaker, text, out_path)
        results.append((speaker, path))

    if audio_dir:
        manifest = [{"speaker": spk, "file": os.path.basename(p)} for spk, p in results]
        with open(os.path.join(audio_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    return results


def load_turns_from_dir(audio_dir: str) -> list[tuple[str, str]]:
    """Load (speaker, path) turns from a previously saved audio_dir."""
    manifest_path = os.path.join(audio_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        return []
    with open(manifest_path) as f:
        manifest = json.load(f)
    turns = []
    for entry in manifest:
        path = os.path.join(audio_dir, entry["file"])
        if not os.path.exists(path):
            print(f"Warning: cached audio file missing: {path}", file=sys.stderr)
            return []
        turns.append((entry["speaker"], path))
    return turns


# ---------------------------------------------------------------------------
# Step 5 — Stitch Audio
# ---------------------------------------------------------------------------

_FFMPEG_MSG = (
    "ffmpeg is required for MP4 export. Install with: "
    "brew install ffmpeg  OR  sudo apt install ffmpeg"
)


def _find_working_binary(name: str) -> str | None:
    """Return the path to a working ffmpeg/ffprobe binary, skipping broken ones."""
    candidates: list[str] = []
    found = shutil.which(name)
    if found:
        candidates.append(found)
    # Common Homebrew locations not always on PATH
    for prefix in ("/opt/homebrew/bin", "/usr/local/bin"):
        path = os.path.join(prefix, name)
        if path not in candidates and os.path.isfile(path):
            candidates.append(path)
    for path in candidates:
        try:
            result = subprocess.run([path, "-version"], capture_output=True, timeout=5)
            if result.returncode == 0:
                return path
        except Exception:
            continue
    return None


def _patch_pydub() -> None:
    """Point pydub at working ffmpeg/ffprobe binaries."""
    ffmpeg = _find_working_binary("ffmpeg")
    ffprobe = _find_working_binary("ffprobe")
    if ffmpeg:
        AudioSegment.converter = ffmpeg
        pydub.utils.get_encoder_name = lambda: ffmpeg
    if ffprobe:
        pydub.utils.get_prober_name = lambda: ffprobe


def stitch_audio(turns: list[tuple[str, str]], arxiv_id: str, output_dir: str) -> str:
    """Stitch MP3 turns into a single MP4 file. Returns output path."""
    if not _find_working_binary("ffmpeg"):
        print(_FFMPEG_MSG)
        sys.exit(1)
    _patch_pydub()

    silence_between = AudioSegment.silent(duration=750)
    silence_lead = AudioSegment.silent(duration=500)
    silence_tail = AudioSegment.silent(duration=1000)

    combined = silence_lead
    for i, (_, audio_path) in enumerate(turns):
        segment = AudioSegment.from_mp3(audio_path)
        combined += segment
        if i < len(turns) - 1:
            combined += silence_between
    combined += silence_tail

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{arxiv_id}.mp4")

    try:
        combined.export(out_path, format="mp4", codec="aac")
    except Exception as e:
        err = str(e).lower()
        if "ffmpeg" in err or "encoder" in err or "codec" in err or "avconv" in err:
            print(_FFMPEG_MSG)
            sys.exit(1)
        raise

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert an arxiv paper into a voiced podcast MP4."
    )
    parser.add_argument("api_key", help="OpenAI API key (sk-...)")
    parser.add_argument("arxiv_id", help="arxiv paper ID or full URL")
    parser.add_argument("conversation_length", type=int, help="Number of dialogue turns [4, 120]")
    parser.add_argument("output_dir", help="Output directory for the MP4 file")
    parser.add_argument(
        "--audio-dir",
        metavar="DIR",
        help="Directory to save/load intermediate MP3 files. If MP3s already exist "
             "there from a previous run, synthesis is skipped entirely.",
    )
    args = parser.parse_args()

    if not 4 <= args.conversation_length <= 120:
        parser.error(f"conversation_length must be between 4 and 120, got {args.conversation_length}")

    # Normalize arxiv ID (strip URL prefix)
    arxiv_id = re.sub(r"https?://arxiv\.org/abs/", "", args.arxiv_id).strip()

    client = openai.OpenAI(api_key=args.api_key)
    audio_dir = args.audio_dir

    temp_files: list[str] = []

    try:
        # Check for cached audio first
        cached_turns = load_turns_from_dir(audio_dir) if audio_dir else []

        if cached_turns:
            print(f"[4/5] Loading {len(cached_turns)} cached audio turns from {audio_dir}...", flush=True)
            turns = cached_turns
        else:
            # Step 1
            print(f"[1/5] Fetching paper {arxiv_id}...", flush=True)
            paper = fetch_paper(arxiv_id)
            if paper["pdf_path"]:
                temp_files.append(paper["pdf_path"])

            # Step 2
            print(f"[2/5] Summarizing paper (target: {args.conversation_length} turns)...", flush=True)
            summary = summarize_paper(client, paper, args.conversation_length)

            # Step 3
            print("[3/5] Generating dialogue script...", flush=True)
            try:
                dialogue = generate_dialogue(client, summary, args.conversation_length)
            except ValueError as e:
                print(f"Error generating dialogue: {e}")
                sys.exit(1)

            # Step 4
            print(f"[4/5] Synthesizing voices ({len(dialogue)} turns)...", flush=True)
            try:
                turns = synthesize_all(client, dialogue, audio_dir=audio_dir)
            except openai.OpenAIError as e:
                print(f"OpenAI API error during TTS: {e}")
                sys.exit(1)
            if not audio_dir:
                for _, path in turns:
                    temp_files.append(path)

        # Step 5
        print("[5/5] Stitching audio and writing output...", flush=True)
        try:
            out_path = stitch_audio(turns, arxiv_id, args.output_dir)
        except PermissionError:
            print(f"Permission denied: cannot write to '{args.output_dir}'")
            sys.exit(1)

        print(f"Done -> {out_path}")

    except openai.OpenAIError as e:
        print(f"OpenAI API error: {e}")
        sys.exit(1)
    finally:
        for path in temp_files:
            try:
                if path and os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass


if __name__ == "__main__":
    main()
