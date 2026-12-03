# iPhone User Guide — RAG Chatbot

A chat assistant that answers questions **only** from the *iPhone User Guide
(iOS 7.1)* PDF. Every answer cites the page and section it comes from. When the
guide has no answer, the assistant says so instead of guessing.

| | |
|---|---|
| Orchestration | LangGraph / LangChain |
| Vector store | Qdrant Cloud (free tier), **already populated** |
| Embedding model | `BAAI/bge-base-en-v1.5` (v1.5, ONNX), run locally with `fastembed==0.9.1` |
| Re-ranker | `BAAI/bge-reranker-base` (ONNX), run locally with `fastembed==0.9.1` |
| Chat model | OpenAI GPT-4o mini: `openai/gpt-4o-mini` on OpenRouter (snapshot `gpt-4o-mini-2024-07-18`), temperature 0 |
| UI | Chainlit, on port **8000** |

---

## Run it

The vector index is already in Qdrant Cloud, so there is **no ingestion step**
and **no step beyond these five**:

```bash
git clone https://github.com/mu7amed-adell/Rag_chatbot_iphone_usecase.git
cd Rag_chatbot_iphone_usecase
cp .env.example .env              # then fill in the three required values below
docker build -t chatbot:1.0 .
docker run -p 8000:8000 --env-file .env chatbot:1.0
```

Open **http://localhost:8000** and start chatting.

**Port:** the app listens on **8000**. To use another port, set `UI_PORT` in
`.env` and map the same number on both sides (`UI_PORT=9000` → `-p 9000:9000`).

**Required in `.env`** (every other variable has a working default; see `.env.example`):

| Variable | Value |
|---|---|
| `OPENROUTER_API_KEY` | **Your own** OpenRouter key, from https://openrouter.ai/keys. It is the only paid part, and a conversation costs a fraction of a cent |
| `QDRANT_URL` | The Qdrant Cloud cluster URL, provided with the submission |
| `QDRANT_API_KEY` | A **read-only** Qdrant key, provided with the submission |

**What to expect:**
- **The first build** takes about 11 minutes, mostly downloads. Both local
  models (1.3 GB) are baked into the image, so nothing is downloaded when the
  container starts.
- **The container** is ready about 40 seconds after `docker run`. It prints
  `Open http://localhost:8000 in your browser` when it is ready.

**Try:** *How do I take a screenshot?* → *How do I turn on VoiceOver?* → *How
do I turn it off?* (a follow-up) → *How do I make a pizza?* (out of scope).
Click a footnote under an answer to read the exact passage from the guide.

### System requirements

| | |
|---|---|
| Memory | About **1.9 GB** once both local models are loaded (measured with `docker stats`); give Docker **at least 3 GB** to leave room while answering |
| Disk | About 3.4 GB for the image |
| CPU | Any x86-64 CPU; no GPU needed |
| Network | Outbound HTTPS to Qdrant Cloud and OpenRouter |

---

## Example conversation

Real answers from the running app. Each footnote is clickable in the UI and
opens the cited passage; the screenshot links show each turn as it appears in
the chat.

**You:** okay how can i set up the touch id ?

> To set up Touch ID, follow these steps:
> 1. Go to Settings > Touch ID & Passcode.
> 2. Choose whether you want to use a fingerprint to unlock your iPhone and to make purchases in the iTunes Store, App Store, or iBooks Store.
> 3. Tap 'Add a Fingerprint' and follow the onscreen instructions.
> 4. You can add multiple fingerprints if desired. [1]
>
> `[1] Basics › Security › Touch ID sensor · p. 38`

[Screenshot](assets/image1.png)

**You:** tell me about the voiceover feature

> VoiceOver is an accessibility feature that describes aloud what appears on the screen, allowing you to use your iPhone without needing to see it. To use VoiceOver, you can turn it on by going to Settings > General > Accessibility > VoiceOver, or by using the Accessibility Shortcut. Once activated, you can explore the screen by dragging your finger over it, and VoiceOver will speak each item you touch. To select an item, tap it or lift your finger while dragging over it. [1][2]
>
> `[1] Accessibility › VoiceOver · p. 127`<br>
> `[2] Accessibility › VoiceOver › VoiceOver basics · p. 127`

[Screenshot](assets/image2.png)

**You:** can I use it when the iphone is locked? *(a follow-up: "it" is VoiceOver)*

> The guide does not state whether you can fully use VoiceOver to navigate the iPhone when it is locked. However, it mentions that notifications are spoken even if the iPhone is locked, and VoiceOver indicates when the screen is locked or unlocked. [1][2]
>
> `[1] Accessibility › VoiceOver › Use iPhone with VoiceOver · pp. 129–130`<br>
> `[2] Accessibility › VoiceOver · p. 127`

[Screenshot](assets/image2.1.png)

**You:** give a brief of the iphone features

> The iPhone features include various accessibility options such as VoiceOver, support for braille displays, Siri, Zoom, and options for text display like Invert Colors and Speak Selection. It also has security features to protect your information. You can find detailed information about your iPhone by going to Settings > General > About. [1][2][3]
>
> `[1] iPhone at a Glance · pp. 8–10`<br>
> `[2] Accessibility › Accessibility features · p. 126`<br>
> `[3] Basics › Security · p. 37`

[Screenshot](assets/image3.png)

**You:** tell me about the camera specifically

> With the camera on your iPhone, you can take still photos, HD videos, square-format photos, panoramas, and slow-motion videos. To use the camera, follow these steps:
> 1. Open the Camera app by swiping up from the Lock screen or from Control Center.
> 2. Choose a mode by dragging the screen left or right to select Slo-Mo, Video, Photo, Square, or Pano.
> 3. To take a photo, select Photo mode and tap the shutter button or press either volume button.
> 4. To shoot a video, select Video mode and tap the shutter button to start and stop recording.
> 5. To capture a screenshot, press and release the Sleep/Wake and Home buttons simultaneously. [1][2][3][4]
>
> `[1] Camera › Camera at a glance · p. 78`<br>
> `[2] Camera › Take photos and videos · p. 79`

[Screenshot](assets/image4.png)

**You:** what other things i can do with it? *(a follow-up: "it" is the camera)*

> With the iPhone camera, you can do several things beyond taking standard photos and videos:
> 1. Choose different modes such as Slo-Mo, Video, Photo, Square, or Pano by dragging the screen left or right.
> 2. Take rapid-fire shots in burst mode by touching and holding the shutter button (available on iPhone 5s and later).
> 3. Apply filters to your photos, such as black & white (available on iPhone 4s and later).
> 4. Snap a still photo while recording video by tapping the shutter button in the lower-left corner (available on iPhone 5 and later).
> 5. Zoom in or out by stretching or pinching the image on the screen.
> 6. Set specific sections of a video to play back in slow motion during editing. [1][2]
>
> `[1] Camera › Take photos and videos · p. 79`<br>
> `[2] Camera › Take photos and videos · pp. 79–80`

[Screenshot](assets/image4.1.png)

---

## How it works

![The LangGraph pipeline](assets/graph.png)

1. **Guardrail.** Blocks prompt injection, command injection, obfuscated text
   and floods: first with regexes (instant), then with an LLM check. A blocked
   message gets a fixed refusal and is kept out of the conversation history.
2. **Context analyzer.** Labels the message (greeting, out of scope, follow-up
   or new question) and writes a clean, self-contained search question:
   *"How do I turn it off?"* → *"How do I turn off VoiceOver?"*. Greetings and
   off-topic messages get a short reply and never touch the guide.
3. **Retrieve.** A vector search finds 12 candidate passages, then a
   cross-encoder re-ranks them and keeps the best 5. If none is relevant
   enough, the assistant says it couldn't find the answer in the guide.
4. **Answer from verified evidence.** The model first copies, word for word,
   the sentences it relies on; the code checks every quote against the
   passage. Then it writes the answer in its own words. **No verified quote
   means no answer.**
5. **Cite.** Answers carry footnotes `[1]` showing `Section › Subsection ·
   p. N`. The pages and sections come from stored metadata, never from the
   model's text. Each footnote expands to the cited passage.

Answers stream token by token, and each browser session keeps its own
conversation memory, so follow-ups work.

---

## Ingestion

`python -m backend.ingestion` was run once, before submission, to populate
Qdrant (it is not needed to run the app):

1. **Parse.** PyMuPDF reads the PDF with font information. The PDF has no
   bookmarks, so chapters, sections and subsections are detected from their
   font sizes. That detection matches the guide's printed Contents exactly:
   36/36 chapters and 212/212 sections.
2. **Chunk** along the guide's structure: a whole section when it fits,
   otherwise split at subheadings, then blocks, then list items. Chunks are at
   most 400 tokens and start with their breadcrumb
   (`Accessibility > VoiceOver   > VoiceOver basics`). The result is 242 chunks.
3. **Store** each chunk in Qdrant with its embedding and its page range,
   section path and source, which is what the citations are built from.

Re-running ingestion needs the PDF at `data/iphone_user_guide.pdf` and a
read-write Qdrant key:

```bash
pip install -r requirements-ingest.txt
python -m backend.ingestion            # add --recreate to rebuild the collection
```

---

## Configuration and secrets

- All settings are read from `.env` and validated at startup; a missing or
  invalid value stops the app with a message naming the variable.
- `.env` is git-ignored and has never been committed. A gitleaks pre-commit
  hook blocks any commit containing a key, and `.dockerignore` keeps `.env`
  out of the image; keys arrive only at run time through `--env-file`.
- Keys are masked in logs and error messages.
- Optional LangSmith tracing is off by default (`LANGSMITH_TRACING=true` to enable).

---

## Project layout

```
backend/
├── settings.py     settings from .env
├── shared.py       embedding model and Qdrant client
├── ingestion/      PDF → chunks → Qdrant (run once)
├── retrieval/      vector search and re-ranking
└── graph/          the LangGraph pipeline; one file per node in nodes/
frontend/           Chainlit UI
dev/                tests and diagnostic scripts (not in the image)
Dockerfile · .env.example · requirements.txt · requirements-ingest.txt
```

---

## Development

```bash
pip install -r requirements-ingest.txt -r dev/requirements-dev.txt
python -m pytest dev/tests                                    # 38 tests, no network needed
python -m frontend                                            # run the UI without Docker
python -m dev.scripts.ask --conversation "q1" "q2"            # a conversation in the terminal
python -m dev.scripts.search "question" --rerank              # retrieved chunks, use --rerank to see re-ranking
```
