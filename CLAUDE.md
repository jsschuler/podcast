# arxiv-to-podcast

Convert any arxiv paper into a voiced Alice-and-Bob dialogue podcast, saved as an MP4 audio file.

## Overview

This tool fetches an arxiv paper, uses the OpenAI API to summarize it and script a two-character conversation, synthesizes male and female voices via OpenAI TTS, stitches the audio together with natural pauses using `pydub`, and writes the result as an MP4 (AAC-in-M4A container) to a user-specified output directory.

## Usage

```bash
python arxiv_podcast.py <api_key> <arxiv_id> <conversation_length> <output_dir>
```

### Positional Arguments

| Position | Name | Type | Description |
|----------|------|------|-------------|
| 1 | `api_key` | `str` | OpenAI API key (sk-...) |
| 2 | `arxiv_id` | `str` | arxiv paper ID, e.g. `2301.07041` or full URL `https://arxiv.org/abs/2301.07041` |
| 3 | `conversation_length` | `int` | Target number of dialogue exchanges (speaker turns). Minimum 4, maximum 40. Controls summary depth and script length. |
| 4 | `output_dir` | `str` | Path to directory where the output MP4 will be written. Created if it does not exist. |

### Example

```bash
python arxiv_podcast.py sk-abc123 2301.07041 12 ~/podcasts
```

This produces `~/podcasts/2301.07041.mp4`.

## File Structure

```
arxiv_podcast.py        # Main entry point — all logic lives here (single-file script)
requirements.txt        # Python dependencies
CLAUDE.md               # This file
```

## Pipeline (in order)

### Step 1 — Fetch Paper (`fetch_paper`)

- Use the `arxiv` Python library to retrieve paper metadata and abstract.
- Download the PDF to a temp file via `arxiv`'s `.download_pdf()`. Store the path for use in Step 2.
- Strip the arxiv ID from either a bare ID string or a full URL.
- Return a dict: `{title, authors, abstract, pdf_path}`.

### Step 2 — Summarize (`summarize_paper`)

- **Upload the PDF** to the OpenAI Files API before calling the chat endpoint:
  ```python
  with open(pdf_path, "rb") as f:
      file_obj = client.files.create(file=f, purpose="assistants")
  file_id = file_obj.id
  ```
- Call `openai.chat.completions.create` with model `gpt-4o` using the uploaded file as a document attachment in the user message content array:
  ```python
  messages=[
      {"role": "system", "content": system_prompt},
      {"role": "user", "content": [
          {"type": "text", "text": f"Title: {title}\nAuthors: {authors}\n\nPlease summarize this paper."},
          {"type": "file", "file": {"file_id": file_id}},
      ]},
  ]
  ```
- System prompt: instruct the model to produce a technical but accessible summary sized to support `conversation_length` exchanges. Longer conversations need richer summaries.
- Scale `max_tokens` linearly: `base = 300`, add `~80` tokens per exchange beyond 4. Cap at `3000`.
- **Delete the uploaded file** after the response is received: `client.files.delete(file_id)`.
- If file upload fails for any reason, fall back gracefully to sending only the abstract as plain text in the user message, with a warning printed to stderr.
- Return the summary string.

### Step 3 — Script Dialogue (`generate_dialogue`)

- Call `openai.chat.completions.create` with model `gpt-4o`.
- System prompt: produce **exactly** `conversation_length` speaker turns alternating Alice and Bob. Alice speaks first. Each turn is one paragraph. Use natural spoken English — contractions, questions, reactions. Alice is curious and asks probing questions; Bob explains clearly with enthusiasm. Do not use bullet points or headers inside the script.
- Return a list of dicts: `[{"speaker": "Alice"|"Bob", "text": "..."}]`.
- Parse the response by splitting on `Alice:` / `Bob:` markers. If parsing yields fewer than 2 turns, raise a `ValueError` with a clear message.
- Request JSON output via `response_format={"type": "json_object"}` with schema `{"dialogue": [{"speaker": ..., "text": ...}]}`.

### Step 4 — Synthesize Voices (`synthesize_turn`)

- Use `openai.audio.speech.create`.
- Alice → voice `"shimmer"` (female).
- Bob → voice `"onyx"` (male).
- Model: `tts-1`.
- Response format: `mp3`.
- Write each turn to a temp file and return the path.
- Wrap in a helper that processes all turns and returns an ordered list of `(speaker, audio_path)` tuples.

### Step 5 — Stitch Audio (`stitch_audio`)

- Use `pydub.AudioSegment`.
- Between turns: insert `750ms` of silence.
- At the start: insert `500ms` of silence (lead-in).
- At the end: insert `1000ms` of silence (tail).
- Export as MP4 (AAC): `combined.export(out_path, format="mp4", codec="aac")`.
- Output filename: `<arxiv_id>.mp4` inside `output_dir`.

### Step 6 — Cleanup

- Delete all temp MP3 files and the temp PDF after stitching, regardless of success/failure (use `try/finally`).
- Also ensure the OpenAI uploaded file is deleted (see Step 2 `finally` block).

## Error Handling

- Invalid arxiv ID → print clear message and `sys.exit(1)`.
- OpenAI API errors → catch `openai.OpenAIError`, print message, exit(1).
- `conversation_length` not an integer or out of range [4, 40] → `argparse`-style validation with helpful message.
- Output directory not writable → catch `PermissionError`, print message, exit(1).
- `ffmpeg` not found (needed by pydub for MP4 export) → catch the pydub error and print: `"ffmpeg is required for MP4 export. Install with: brew install ffmpeg  OR  sudo apt install ffmpeg"`, then exit(1).

## Dependencies

List in `requirements.txt`:

```
arxiv>=2.1.0
openai>=1.30.0
pydub>=0.25.1
```

System dependency (not pip): `ffmpeg` must be installed and on `PATH`.

### Installing

```bash
pip install -r requirements.txt
# macOS
brew install ffmpeg
# Ubuntu/Debian
sudo apt install ffmpeg
```

## Implementation Notes

- **Single file**: keep all logic in `arxiv_podcast.py`. No submodules needed.
- **Temp files**: use `tempfile.mkstemp(suffix=".mp3")` for each TTS turn, and `tempfile.mkstemp(suffix=".pdf")` for the downloaded arxiv PDF. Store all temp paths in a list and clean up in a `finally` block.
- **PDF upload lifecycle**: upload → summarize → `client.files.delete(file_id)`. The delete call goes in a `finally` block so the file is removed from OpenAI storage even if summarization raises an exception.
- **Fallback**: if the PDF download or file upload fails, warn to stderr and fall back to passing only the abstract as plain text to the summarization prompt.
- **Dialogue JSON schema** passed in system prompt:
  ```json
  {
    "dialogue": [
      {"speaker": "Alice", "text": "..."},
      {"speaker": "Bob",   "text": "..."}
    ]
  }
  ```
- **Progress output**: print a one-line status to stdout at each stage:
  ```
  [1/5] Fetching paper 2301.07041...
  [2/5] Summarizing paper (target: 12 turns)...
  [3/5] Generating dialogue script...
  [4/5] Synthesizing voices (12 turns)...
  [5/5] Stitching audio and writing output...
  Done → /home/user/podcasts/2301.07041.mp4
  ```
- **No external config files**: the API key is passed on the command line only. Do not read from environment variables or `.env` files unless the user modifies the script themselves.

## Constraints and Non-Goals

- Does not add background music.
- Does not produce video frames; the MP4 container holds audio only (standard for podcast distribution).
- Does not cache API responses between runs.
- Does not support non-English papers (output language will follow the paper's abstract language but is not guaranteed to be accurate for non-English inputs).
