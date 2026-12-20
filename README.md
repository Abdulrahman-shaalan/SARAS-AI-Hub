<div align="center">

# SARAS AI Hub

**Vision · Memory · Intelligence**

A local, privacy-first AI control center: live object detection, face identity with blink liveness, role-based access, a 2D digital twin and an on-device AI assistant.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-backend-000000?logo=flask&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-vision-5C3EE8?logo=opencv&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-black)

</div>

![SARAS dashboard: live detection, digital twin and AI chat](docs/screenshots/dashboard.png)

**SARAS** runs on your own machine. It watches a live camera feed, detects and tracks objects, recognizes registered people, controls access by identity, and lets you talk to the system through a local AI assistant. Camera frames and face data never leave the computer.

It is a general-purpose platform. The same core (vision + identity + assistant + digital twin) can be adapted to a specific deployment such as a lab, an office entrance, a workshop or a robot.

> Graduation project by **Abdulrahman Shaalan**, built solo.

## Contents

- [Features](#features)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [How the blink liveness check works](#how-the-blink-liveness-check-works)
- [Main API endpoints](#main-api-endpoints)
- [Privacy & security](#privacy--security)
- [Roadmap](#roadmap)

---

## Features

| Area | What it does |
|---|---|
| **Live Vision** | Real-time object detection with YOLOv8 and stable, smoothed boxes on the camera feed. Shows real FPS, latency and resolution. |
| **Smart filtering** | People keep a lower confidence threshold. Other objects need more confidence, with per-label overrides for common false positives (e.g. striped fabric seen as a `tie`). |
| **Face identity** | Registers people with several samples each and recognizes the largest face. Returns *Unknown* when the match is uncertain instead of guessing a name. |
| **Liveness check (anti-photo)** | Face login requires a natural **eye blink**, measured with the Eye Aspect Ratio over a ~3-second burst of frames. A printed photo or a picture on a phone is rejected. |
| **Access control** | Session-based roles (`full_control`, `user`, `guest`) with a privacy mode for unknown people. Login by face, PIN or user ID; passwords are hashed. Only `full_control` users can register or delete identities. |
| **2D Digital Twin** | A live map of the detected objects with readable names, positions, a dynamic object list and a details panel. |
| **AI assistant** | A chat and voice assistant that answers questions about the scene. It uses a **local LLM through Ollama** by default, with OpenRouter as an optional cloud fallback. |
| **Robot Briefing** | A one-line live status summary: system, camera, identity, boxes and chat. |
| **Scene memory** | Snapshots, scene comparison (what appeared, disappeared or moved) and a focus/tracking mode for one object. |

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        L[Login page<br/>face · PIN · user ID]
        D[Dashboard<br/>live boxes · twin · chat]
    end
    subgraph Flask["Flask server (saras_app.py)"]
        A[Access control<br/>sessions & roles]
        V[SarasVision<br/>YOLOv8 + filtering]
        F[SarasFaceIdentity<br/>face_recognition]
        LV[Liveness<br/>EAR blink check]
        B[SarasBrain<br/>focus · memory]
        AI[AI assistant]
    end
    O[(Ollama<br/>local LLM)]
    DB[(Face DB<br/>local only)]

    L -- frame burst --> LV --> F --> A
    D -- camera frames --> V --> B
    D -- chat --> AI --> O
    F --- DB
    A --> D
```

## Tech stack

- **Backend:** Python 3.11, Flask
- **Vision:** OpenCV, Ultralytics YOLOv8 (`yolov8n` / `yolov8s`)
- **Identity:** `face_recognition` (dlib), Eye-Aspect-Ratio blink liveness
- **AI:** Ollama (local LLM, default `qwen2.5:3b`), optional OpenRouter
- **Frontend:** JavaScript, HTML, CSS, Canvas (digital twin), Web Speech API

## Project structure

```
saras_app.py        Flask app: routes, access control, status APIs
vision.py           SarasVision: YOLO detection, filtering, smoothing, scene summary
face_identity.py    SarasFaceIdentity: face registration and recognition
liveness.py         Blink (EAR) liveness check for face login
identity_system.py  Identity / privacy / access state shared across the app
ai_brain.py         AI assistant (Ollama / OpenRouter)
brain.py            SarasBrain: focus, goals, short-term memory
speech.py           Speech-to-text for voice commands
web_server.py       Local runner (port 5001)
templates/          index (dashboard), login, identity, face pages
static/js/          app.js (dashboard), login.js, identity.js
```

## Getting started

### 1. Requirements

- Python 3.11
- `cmake` (needed to build dlib for `face_recognition`). On macOS: `brew install cmake`
- A webcam
- Optional: [Ollama](https://ollama.com) for the local AI assistant

### 2. Install

```bash
git clone https://github.com/Abdulrahman-shaalan/SARAS-AI-Hub.git
cd SARAS-AI-Hub
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure

```bash
cp .env.example .env
python3 -c "import secrets; print(secrets.token_hex(32))"   # paste into SARAS_SECRET_KEY
```

The main settings in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `SARAS_SECRET_KEY` | (random) | Signs login sessions. Set it, or sessions reset on every restart. |
| `SARAS_LOGIN_PIN` | empty | PIN for the PIN login tab. Empty means PIN login is disabled. |
| `SARAS_AI_PROVIDER` | `ollama` | `ollama` (local) or `openrouter` (cloud). |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local model name. |
| `SARAS_YOLO_MODEL` | `yolov8n.pt` | `yolov8s.pt` is more accurate but slower. |
| `SARAS_OBJECT_CONFIDENCE` | `0.45` | Minimum confidence for non-person objects. |
| `SARAS_LABEL_CONFIDENCE` | `tie:0.70` | Per-label thresholds, e.g. `tie:0.70,remote:0.60`. |
| `SARAS_FACE_LIVENESS` | `1` | Require a blink for face login. |
| `SARAS_BLINK_RATIO` | `0.75` | A blink means eye openness drops below this fraction of the open-eye value. |

### 4. (Optional) Local AI

```bash
ollama pull qwen2.5:3b
ollama serve
```

### 5. Run

```bash
python web_server.py
```

Open **http://127.0.0.1:5001**.

**First user:** while the face database is empty, the Identity Center lets you register the first person without logging in. Register yourself with `full_control`. After that, only `full_control` users can add or remove identities.

## How the blink liveness check works

<p align="center"><img src="docs/screenshots/login.png" alt="SARAS login page" width="480"></p>

1. The login page captures about 24 small frames over ~3 seconds and sends them in one request to `/login_face_live`.
2. For each frame, the server measures the **Eye Aspect Ratio**: `EAR = (|p2−p6| + |p3−p5|) / (2·|p1−p4|)` for each eye, using the 68-point landmarks.
3. Thresholds are relative to the person's own open-eye EAR. A blink is *open → closed (< 75 %) → open*.
4. Face recognition only runs if a blink is found, on the frame where the eyes are most open. Only then is a session created.
5. The single-frame endpoint `/login_recognize` can no longer start a new session. It only refreshes a session that already belongs to the same person.

**Limits:** blink detection stops printed photos and still images. A replayed video of the real person blinking, or a 3D mask, can still pass. Stronger options are depth cameras or challenge-response (e.g. "turn your head left").

## Main API endpoints

| Endpoint | Method | Purpose | Access |
|---|---|---|---|
| `/login_face_live` | POST | Face login with blink liveness (frame burst) | public |
| `/login_pin`, `/login_user_id` | POST | PIN / user ID + password login | public |
| `/login_demo` | POST | Demo session with `guest` access | public |
| `/logout` | GET/POST | End the session | any |
| `/upload_frame` | POST | Send the latest camera frame | any |
| `/access_status`, `/identity_status` | GET | Current session, identity and system status | any (private fields hidden when logged out) |
| `/identity/register`, `/identity/delete` | POST | Add / remove a person | `full_control` |
| `/identity/users`, `/identity/test` | GET / POST | List people / test recognition | `full_control` |
| `/api/system_health` | GET | Server, camera and model health | any |

## Privacy & security

- Face encodings, snapshots and `.env` are excluded from git (see `.gitignore`).
- Passwords are stored as salted hashes (Werkzeug), and the PIN and secret key live in `.env`.
- Identity management endpoints require a `full_control` session.
- Users who are not logged in do not see the list of registered people or the face-database path in the status APIs.
- `web_server.py` listens on `0.0.0.0` (the local network). Use `127.0.0.1` if you don't want other devices on your network to reach it.

## Roadmap

- Challenge-response liveness (head turn) on top of the blink check
- Applying SARAS to a specific deployment (lab / entrance / robot)
- Splitting `saras_app.py` and `app.js` into smaller modules

## Author

**Abdulrahman Shaalan** · [GitHub](https://github.com/Abdulrahman-shaalan)
