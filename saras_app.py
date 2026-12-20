# saras_app.py
# Developed by Abdulrahman Shaalan

import base64
import hmac
import os
import secrets
import threading
import time
import traceback
from typing import Optional, Tuple

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory, session
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from identity_system import SarasIdentitySystem

from vision import SarasVision

try:
    from speech import SarasSpeech
except Exception:
    SarasSpeech = None

try:
    from brain import SarasBrain
except Exception:
    SarasBrain = None

try:
    from ai_brain import SarasAIBrain
except Exception:
    SarasAIBrain = None

try:
    from face_identity import SarasFaceIdentity
except Exception:
    SarasFaceIdentity = None

try:
    from liveness import BlinkLivenessChecker
except Exception:
    BlinkLivenessChecker = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

app = Flask(
    __name__,
    template_folder=TEMPLATE_DIR,
    static_folder=STATIC_DIR,
    static_url_path="/static",
)
app.secret_key = os.getenv("SARAS_SECRET_KEY", "").strip() or secrets.token_hex(32)
if not os.getenv("SARAS_SECRET_KEY", "").strip():
    print("[SARAS] SARAS_SECRET_KEY is not set: using a random key (sessions reset on restart).")

ANALYSIS_DIR = os.path.join(STATIC_DIR, "analysis")
SNAPSHOT_DIR = os.path.join(STATIC_DIR, "snapshots")
TEMP_DIR = os.path.join(STATIC_DIR, "temp")
DATA_DIR = os.path.join(BASE_DIR, "data")

for folder in [STATIC_DIR, TEMPLATE_DIR, ANALYSIS_DIR, SNAPSHOT_DIR, TEMP_DIR, DATA_DIR]:
    os.makedirs(folder, exist_ok=True)

# Auto-create known_faces.dat if missing so face recognition works on first run
KNOWN_FACES_PATH = os.path.join(DATA_DIR, "known_faces.dat")
if not os.path.exists(KNOWN_FACES_PATH):
    import pickle
    with open(KNOWN_FACES_PATH, "wb") as _f:
        pickle.dump({"encodings": [], "names": []}, _f)
    print("[SARAS] known_faces.dat created automatically.")


# YOLO model: yolov8n.pt (fast) or yolov8s.pt (more accurate, slower).
YOLO_MODEL_PATH = os.getenv("SARAS_YOLO_MODEL", "yolov8n.pt").strip() or "yolov8n.pt"
if not os.path.exists(YOLO_MODEL_PATH):
    print(f"[SARAS] {YOLO_MODEL_PATH} not found, falling back to yolov8n.pt")
    YOLO_MODEL_PATH = "yolov8n.pt"
print(f"[SARAS] Vision model: {YOLO_MODEL_PATH}")

vision = SarasVision(
    model_path=YOLO_MODEL_PATH,
    analysis_dir=ANALYSIS_DIR,
    min_confidence=0.35,
    live_confidence=0.38,
    min_box_area=1600,
    smoothing_alpha=0.60,
    detection_cache_ttl=1.0,
    max_history=12,
)

speech_engine = SarasSpeech() if SarasSpeech is not None else None
brain = SarasBrain() if SarasBrain is not None else None
general_ai = SarasAIBrain() if SarasAIBrain is not None else None

face_identity = (
    SarasFaceIdentity(
        database_path=os.path.join(DATA_DIR, "known_faces.dat"),
        tolerance=0.50,
        detection_model="hog",
        resize_width=320,
    )
    if SarasFaceIdentity is not None
    else None
)

identity_system = SarasIdentitySystem(
    face_identity=face_identity,
    vision=vision,
)

# =========================================================
# Phase 1: Frame staleness + recognition concurrency guards
# =========================================================

# Maximum age in seconds for a frame to be considered fresh for recognition.
LATEST_FRAME_MAX_AGE_SECONDS = 2.5

# Global lock: prevents two face_recognition calls from running simultaneously.
# dlib (used by face_recognition) is not fully thread-safe under load.
recognition_lock = threading.Lock()

# Face login liveness (blink check). On by default; set SARAS_FACE_LIVENESS=0 to disable.
FACE_LIVENESS_REQUIRED = os.getenv("SARAS_FACE_LIVENESS", "1").strip().lower() not in ("0", "false", "no", "off")
LIVENESS_MAX_FRAMES = 40
liveness_checker = BlinkLivenessChecker() if BlinkLivenessChecker is not None else None
print(f"[SARAS] Face liveness required: {FACE_LIVENESS_REQUIRED} (engine available: {bool(liveness_checker and liveness_checker.available)})")

# Uptime tracking — set once at startup.
APP_START_TIME = time.time()

print("[SARAS] recognition_lock, LATEST_FRAME_MAX_AGE_SECONDS and APP_START_TIME initialised.")


# =========================================================
# Safe Face Recognition Filter
# Prevent SARAS from accepting weak / wrong matches.
# =========================================================

FACE_MIN_CONFIDENCE = 0.55
FACE_MAX_DISTANCE = 0.50

def _safe_face_result(result: dict) -> dict:
    """
    Force weak face matches to Unknown.

    This prevents a non-registered or unclear face from being shown as an
    existing user name. The UI should never show Recognized when the match
    is weak or outside the accepted distance threshold.
    """
    if not isinstance(result, dict):
        return {
            "known": False,
            "granted": False,
            "name": "Unknown",
            "current_user": "Unknown",
            "access_level": "limited",
            "privacy_mode": True,
            "face_count": 0,
            "confidence": 0.0,
            "distance": None,
            "message": "Invalid face recognition result. Privacy mode is active.",
        }

    safe = dict(result)

    known = bool(safe.get("known", False))
    confidence = float(safe.get("confidence", 0.0) or 0.0)
    distance = safe.get("distance")

    try:
        distance_value = float(distance) if distance is not None else None
    except (TypeError, ValueError):
        distance_value = None

    weak_confidence = confidence < FACE_MIN_CONFIDENCE
    weak_distance = distance_value is not None and distance_value > FACE_MAX_DISTANCE

    if known and (weak_confidence or weak_distance):
        safe["known"] = False
        safe["granted"] = False
        safe["name"] = "Unknown"
        safe["current_user"] = "Unknown"
        safe["access_level"] = "limited"
        safe["privacy_mode"] = True
        safe["message"] = (
            "Face detected, but confidence is too weak or distance is unsafe. "
            "SARAS will keep this person as Unknown to prevent wrong recognition."
        )

    return safe


def _install_safe_face_filter() -> None:
    """Wrap face_identity.recognize_from_frame once so all routes use the filter."""
    if face_identity is None:
        return

    if getattr(face_identity, "_saras_safe_filter_installed", False):
        return

    original_recognize = face_identity.recognize_from_frame

    def safe_recognize_from_frame(frame):
        raw_result = original_recognize(frame)
        return _safe_face_result(raw_result)

    face_identity.recognize_from_frame = safe_recognize_from_frame
    face_identity._saras_safe_filter_installed = True


_install_safe_face_filter()


scene_memory = {
    "last_scene_summary": "No scene has been analyzed yet.",
    "last_detected_objects": [],
    "last_primary_object": "None",
    "last_positions": {},
    "last_user_command": "None",
    "last_response": "None",
    "last_analysis_time": None,
    "previous_scene_summary": "None",
    "previous_detected_objects": [],
    "previous_primary_object": "None",
}


focus_state = {
    "target": None,
    "updated_at": None,
}


tracking_state = {
    "active": False,
    "target": None,
    "status": "inactive",
    "position": "unknown",
    "friendly_position": "unknown",
    "last_position": "unknown",
    "movement": "none",
    "confidence": 0.0,
    "lost_count": 0,
    "updated_at": None,
}


scene_change_state = {
    "previous_snapshot": None,
    "current_snapshot": None,
    "last_comparison": {
        "appeared": [],
        "disappeared": [],
        "count_changes": [],
        "moved": [],
        "summary": "No scene comparison is available yet.",
    },
    "updated_at": None,
}


safety_state = {
    "vision_quality": "unknown",
    "brightness": 0.0,
    "brightness_level": "unknown",
    "confidence_level": "unknown",
    "warning_level": "normal",
    "warnings": [],
    "suggestions": [],
    "summary": "No safety analysis is available yet.",
    "updated_at": None,
}


identity_state = {
    "auto_enabled": True,
    "interval_seconds": 2,
    "last_check_epoch": 0.0,
    "last_check_time": None,
    "known": False,
    "current_user": "Unknown",
    "access_level": "limited",
    "privacy_mode": True,
    "face_count": 0,
    "confidence": 0.0,
    "distance": None,
    "message": "Auto identity is ready.",
}


SENSITIVE_COMMANDS = [
    "delete face",
    "delete snapshot",
    "clear memory",
    "reset memory",
    "system control",
    "admin mode",
]


# =========================================================
# Login Session Helpers
# =========================================================

# Login PIN comes from the environment (.env). If it is not set, PIN login is disabled.
LOGIN_PIN = os.getenv("SARAS_LOGIN_PIN", "").strip()


def _hash_password(password: str) -> str:
    return generate_password_hash(password)


def _password_matches(saved: str, given: str) -> Tuple[bool, bool]:
    """Return (matches, needs_upgrade). Supports old plain-text passwords
    so existing users keep working; they are re-saved as hashes on next login."""
    saved = str(saved or "")
    if saved.startswith(("pbkdf2:", "scrypt:")):
        return check_password_hash(saved, given), False
    if not saved:
        return False, False
    return hmac.compare_digest(saved, given), True


def _set_login_session(name: str, access_level: str, method: str = "unknown", remember: bool = False):
    session["current_user"] = name
    session["access_level"] = access_level
    session["login_method"] = method
    session["privacy_mode"] = False
    session["known"] = True
    session["remember"] = bool(remember)


def _clear_login_session():
    session.pop("current_user", None)
    session.pop("access_level", None)
    session.pop("login_method", None)
    session.pop("privacy_mode", None)
    session.pop("known", None)
    session.pop("remember", None)


def _session_access_payload():
    current_user = session.get("current_user")
    access_level = session.get("access_level")
    login_method = session.get("login_method", "none")

    if current_user:
        # Always trust Identity Center metadata for the final access level.
        # This fixes the issue where a user registered as "user" appears as "full_control"
        # because the face recognition engine returns full_control by default for known faces.
        try:
            if "_apply_identity_meta_to_name" in globals():
                meta_payload = _apply_identity_meta_to_name(current_user, access_level or "user")
                access_level = meta_payload.get("access_level", access_level or "user")
                current_user = meta_payload.get("name", current_user)
        except Exception as exc:
            print(f"[session metadata access warning] {exc}")

        return {
            "success": True,
            "known": True,
            "granted": True,
            "current_user": current_user,
            "name": current_user,
            "access_level": access_level or "user",
            "login_method": login_method,
            "privacy_mode": False,
            "full_control": access_level == "full_control",
            "message": f"Logged in as {current_user}.",
        }

    return None


# =========================================================
# Identity Center protection
# Registering / deleting / listing faces needs a full_control login.
# Exception: the very first registration (empty face database).
# =========================================================

from functools import wraps


def _session_has_full_control() -> bool:
    payload = _session_access_payload()
    return bool(payload and payload.get("access_level") == "full_control")


def _face_database_is_empty() -> bool:
    try:
        return face_identity is not None and len(face_identity.list_known_faces() or []) == 0
    except Exception:
        return False


def require_identity_admin(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if _session_has_full_control() or _face_database_is_empty():
            return view(*args, **kwargs)
        return jsonify({
            "success": False,
            "status": "forbidden",
            "error": "Full control login is required to manage identities.",
            "message": "Full control login is required to manage identities.",
            "users": [],
        }), 403
    return wrapper


# =========================================================
# Basic Helpers
# =========================================================

def _decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    try:
        if "," in data_url:
            _, encoded = data_url.split(",", 1)
        else:
            encoded = data_url

        image_bytes = base64.b64decode(encoded)
        image_np = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_np, cv2.IMREAD_COLOR)
        return frame

    except Exception as exc:
        print(f"[decode image error] {exc}")
        return None


def _safe_list_images(folder: str):
    if not os.path.isdir(folder):
        return []

    allowed_ext = {".jpg", ".jpeg", ".png", ".webp"}
    files = []

    for name in os.listdir(folder):
        full_path = os.path.join(folder, name)
        ext = os.path.splitext(name)[1].lower()

        if os.path.isfile(full_path) and ext in allowed_ext:
            files.append((name, os.path.getmtime(full_path)))

    files.sort(key=lambda item: item[1], reverse=True)
    return [name for name, _ in files]


def _snapshot_url(filename: str) -> str:
    return f"/static/snapshots/{filename}"


def _analysis_url(filename: str) -> str:
    return f"/static/analysis/{filename}"


def _normalize_label(label: str) -> str:
    return str(label or "").lower().strip().replace("_", " ")


def _human_name(label: str) -> str:
    if not label:
        return "None"

    normalized = _normalize_label(label)

    if normalized == "cell phone":
        return "phone"

    return label


def _human_list(items):
    if not items:
        return "nothing"

    cleaned_items = [str(item) for item in items if item]

    if not cleaned_items:
        return "nothing"

    if len(cleaned_items) == 1:
        return cleaned_items[0]

    if len(cleaned_items) == 2:
        return f"{cleaned_items[0]} and {cleaned_items[1]}"

    return ", ".join(cleaned_items[:-1]) + f", and {cleaned_items[-1]}"


def _analysis_labels(analysis: dict):
    detections = analysis.get("detections", []) if isinstance(analysis, dict) else []
    labels = []

    for det in detections:
        label = _human_name(det.get("label", ""))

        if label and label != "None":
            labels.append(label)

    return labels


# =========================================================
# Brain Helpers
# =========================================================

def _sync_brain_with_analysis(analysis: dict) -> None:
    if brain is None or not isinstance(analysis, dict):
        return

    try:
        labels = _analysis_labels(analysis)
        brain.update_vision(labels)
    except Exception as exc:
        print(f"[brain sync error] {exc}")


def _brain_process_query(message: str, fallback_reply: str) -> str:
    if brain is None:
        return fallback_reply

    try:
        brain_reply = brain.process_query(message)

        weak_replies = {
            "",
            "I am thinking...",
            "i am thinking...",
            None,
        }

        if brain_reply in weak_replies:
            return fallback_reply

        lower = message.lower().strip()

        old_system_should_win = any(
            phrase in lower
            for phrase in [
                "what do you see",
                "describe the scene",
                "describe scene",
                "scene",
                "analyze view",
                "analyze scene",
                "count objects",
                "how many objects",
                "where is",
                "is there",
                "do you see",
                "main object",
                "how many people",
                "count people",
            ]
        )

        if old_system_should_win and fallback_reply:
            return fallback_reply

        return brain_reply

    except Exception as exc:
        print(f"[brain process error] {exc}")
        return fallback_reply


def _set_brain_focus(target: Optional[str]) -> None:
    if brain is None:
        return

    try:
        if target:
            brain.set_goal("focus", _human_name(target))
        else:
            if hasattr(brain, "state"):
                brain.state = "IDLE"
            if hasattr(brain, "focused_object"):
                brain.focused_object = None
            if hasattr(brain, "goal"):
                brain.goal = None

    except Exception as exc:
        print(f"[brain focus error] {exc}")


def _set_brain_tracking(target: Optional[str]) -> None:
    if brain is None:
        return

    try:
        if target:
            brain.set_goal("track", _human_name(target))

    except Exception as exc:
        print(f"[brain tracking error] {exc}")


def _brain_status_payload() -> dict:
    if brain is None:
        return {
            "available": False,
            "message": "brain.py is not available.",
        }

    try:
        status = brain.get_status()
        status["available"] = True
        return status

    except Exception as exc:
        return {
            "available": False,
            "message": f"Brain status error: {exc}",
        }


# =========================================================
# General AI Helpers
# =========================================================

def _general_ai_status_payload() -> dict:
    if general_ai is None:
        return {
            "available": False,
            "message": "ai_brain.py is not available.",
        }

    try:
        return general_ai.status()

    except Exception as exc:
        return {
            "available": False,
            "message": f"General AI status error: {exc}",
        }


def _memory_context_text() -> str:
    return (
        f"Last scene: {scene_memory.get('last_scene_summary', 'None')} "
        f"Last objects: {_human_list(scene_memory.get('last_detected_objects', []))}. "
        f"Last main object: {scene_memory.get('last_primary_object', 'None')}. "
        f"Last command: {scene_memory.get('last_user_command', 'None')}. "
        f"Last response: {scene_memory.get('last_response', 'None')}."
    )


def _is_focus_or_memory_question(message: str) -> bool:
    text = message.lower().strip()

    keywords = [
        "focus",
        "track",
        "tracking",
        "what changed",
        "did anything change",
        "remember",
        "memory",
        "last command",
        "last response",
        "previous scene",
        "before",
        "what appeared",
        "what disappeared",
        "did the person move",
        "what moved",
        "movement status",
        "scene change",
        "change status",
        "system health",
        "safety status",
        "vision status",
        "confidence status",
        "is vision clear",
        "is the scene clear",
        "is it dark",
        "lighting status",
        "health status",
        "register face",
        "recognize face",
        "who is in front of me",
        "who am i",
        "who is this",
        "identify face",
        "face status",
        "list known faces",
        "delete face",
        "known faces",
        "identity status",
        "privacy status",
        "who is authorized",
        "auto identity on",
        "enable auto identity",
        "auto identity off",
        "disable auto identity",
        "access status",
        "permission status",
        "am i authorized",
        "do i have full control",
        "privacy mode",
        "full control status",
    ]

    return any(keyword in text for keyword in keywords)


def _is_camera_question(message: str) -> bool:
    text = message.lower().strip()

    camera_phrases = [
        "what do you see",
        "describe the scene",
        "describe scene",
        "analyze scene",
        "analyze view",
        "camera",
        "live vision",
        "visible",
        "snapshot",
        "read text",
        "main object",
        "count objects",
        "how many objects",
        "how many people",
        "count people",
        "where is the person",
        "where is the object",
        "is there a person",
        "do you see a person",
    ]

    if any(phrase in text for phrase in camera_phrases):
        return True

    if _is_focus_or_memory_question(message):
        return True

    requested_object = _extract_object_from_message(message)

    if requested_object and any(
        phrase in text
        for phrase in [
            "where is",
            "is there",
            "do you see",
            "how many",
            "count",
        ]
    ):
        return True

    return False


def _is_general_knowledge_question(message: str) -> bool:
    text = message.lower().strip()

    if not text:
        return False

    if _is_camera_question(message):
        return False

    if _is_focus_or_memory_question(message):
        return False

    return True


def _ask_general_ai(message: str, analysis: dict) -> str:
    if general_ai is None:
        return (
            "The general AI brain is not connected yet. "
            "Please check ai_brain.py and the AI provider."
        )

    use_scene_context = _is_camera_question(message)

    if use_scene_context and isinstance(analysis, dict):
        scene_summary = analysis.get("summary", "No scene summary available.")
        focus_target = _get_focus_payload().get("target", "None")
        memory_summary = _memory_context_text()
    else:
        scene_summary = ""
        focus_target = "None"
        memory_summary = ""

    return general_ai.answer(
        user_message=message,
        scene_summary=scene_summary,
        focus_target=focus_target,
        memory_summary=memory_summary,
    )


# =========================================================
# Focus Helpers
# =========================================================

def _focus_target_internal_name(target: Optional[str]) -> Optional[str]:
    if not target:
        return None

    text = target.lower().strip()

    mapping = {
        "phone": "cell phone",
        "cell phone": "cell phone",
        "mobile": "cell phone",
        "person": "person",
        "people": "person",
        "man": "person",
        "woman": "person",
        "bottle": "bottle",
        "cup": "cup",
        "glass": "wine glass",
        "wine glass": "wine glass",
        "chair": "chair",
        "couch": "couch",
        "sofa": "couch",
        "tv": "tv",
        "television": "tv",
        "laptop": "laptop",
        "remote": "remote",
        "book": "book",
        "bag": "handbag",
        "handbag": "handbag",
        "backpack": "backpack",
    }

    return mapping.get(text, text)


def _set_focus_target(target: Optional[str]) -> None:
    normalized = _focus_target_internal_name(target)
    focus_state["target"] = normalized
    focus_state["updated_at"] = time.strftime("%H:%M:%S")

    _set_brain_focus(normalized)

    if normalized is None:
        _set_tracking_target(None)


def _get_focus_target() -> Optional[str]:
    return focus_state.get("target")


def _get_focus_payload() -> dict:
    target = _get_focus_target()

    return {
        "target": _human_name(target) if target else "None",
        "updated_at": focus_state.get("updated_at"),
    }


# =========================================================
# Smart Tracking Helpers
# =========================================================

def _position_parts(position: str) -> Tuple[str, str]:
    position = (position or "").strip().lower()

    if "-" not in position:
        return "unknown", "unknown"

    horizontal, vertical = position.split("-", 1)
    return horizontal, vertical


def _estimate_movement(previous_position: str, current_position: str) -> str:
    if not previous_position or previous_position == "unknown":
        return "none"

    if not current_position or current_position == "unknown":
        return "none"

    if previous_position == current_position:
        return "stable"

    prev_h, prev_v = _position_parts(previous_position)
    curr_h, curr_v = _position_parts(current_position)

    horizontal_order = {
        "left": 0,
        "center": 1,
        "right": 2,
    }

    vertical_order = {
        "upper": 0,
        "middle": 1,
        "lower": 2,
    }

    if prev_h in horizontal_order and curr_h in horizontal_order:
        if horizontal_order[curr_h] < horizontal_order[prev_h]:
            return "moved_left"
        if horizontal_order[curr_h] > horizontal_order[prev_h]:
            return "moved_right"

    if prev_v in vertical_order and curr_v in vertical_order:
        if vertical_order[curr_v] < vertical_order[prev_v]:
            return "moved_up"
        if vertical_order[curr_v] > vertical_order[prev_v]:
            return "moved_down"

    return "changed_area"


def _set_tracking_target(target: Optional[str]) -> None:
    normalized = _focus_target_internal_name(target)

    if not normalized:
        tracking_state["active"] = False
        tracking_state["target"] = None
        tracking_state["status"] = "inactive"
        tracking_state["position"] = "unknown"
        tracking_state["friendly_position"] = "unknown"
        tracking_state["last_position"] = "unknown"
        tracking_state["movement"] = "none"
        tracking_state["confidence"] = 0.0
        tracking_state["lost_count"] = 0
        tracking_state["updated_at"] = time.strftime("%H:%M:%S")
        return

    tracking_state["active"] = True
    tracking_state["target"] = normalized
    tracking_state["status"] = "temporarily_lost"
    tracking_state["position"] = "unknown"
    tracking_state["friendly_position"] = "unknown"
    tracking_state["last_position"] = "unknown"
    tracking_state["movement"] = "none"
    tracking_state["confidence"] = 0.0
    tracking_state["lost_count"] = 0
    tracking_state["updated_at"] = time.strftime("%H:%M:%S")


def _get_tracking_payload() -> dict:
    target = tracking_state.get("target")

    return {
        "active": tracking_state.get("active", False),
        "target": _human_name(target) if target else "None",
        "status": tracking_state.get("status", "inactive"),
        "position": tracking_state.get("position", "unknown"),
        "friendly_position": tracking_state.get("friendly_position", "unknown"),
        "last_position": tracking_state.get("last_position", "unknown"),
        "movement": tracking_state.get("movement", "none"),
        "confidence": tracking_state.get("confidence", 0.0),
        "lost_count": tracking_state.get("lost_count", 0),
        "updated_at": tracking_state.get("updated_at"),
    }


def _update_tracking_from_analysis(analysis: dict) -> None:
    if not tracking_state.get("active"):
        return

    if not isinstance(analysis, dict):
        return

    target = tracking_state.get("target")

    if not target:
        return

    detections = analysis.get("detections", [])

    target_detections = [
        det for det in detections
        if _normalize_label(det.get("label", "")) == _normalize_label(target)
    ]

    if not target_detections:
        tracking_state["lost_count"] = tracking_state.get("lost_count", 0) + 1

        if tracking_state["lost_count"] <= 3:
            tracking_state["status"] = "temporarily_lost"
        else:
            tracking_state["status"] = "lost"

        tracking_state["movement"] = "none"
        tracking_state["confidence"] = 0.0
        tracking_state["updated_at"] = time.strftime("%H:%M:%S")
        return

    best = max(
        target_detections,
        key=lambda det: float(det.get("confidence", 0.0)),
    )

    current_position = best.get("position", "unknown")
    previous_position = tracking_state.get("position", "unknown")

    movement = _estimate_movement(previous_position, current_position)

    tracking_state["status"] = "visible"
    tracking_state["last_position"] = previous_position
    tracking_state["position"] = current_position
    tracking_state["friendly_position"] = _friendly_position(current_position)
    tracking_state["movement"] = movement
    tracking_state["confidence"] = float(best.get("confidence", 0.0))
    tracking_state["lost_count"] = 0
    tracking_state["updated_at"] = time.strftime("%H:%M:%S")


def _tracking_reply() -> str:
    try:
        analysis = vision.analyze_current_frame(focus_target=_get_focus_target())
        _update_tracking_from_analysis(analysis)
    except Exception:
        pass

    if not tracking_state.get("active"):
        return "Tracking is not active right now."

    target = _human_name(tracking_state.get("target"))
    status = tracking_state.get("status", "inactive")
    friendly_position = tracking_state.get("friendly_position", "unknown")
    last_position = tracking_state.get("last_position", "unknown")
    movement = tracking_state.get("movement", "none")
    confidence = tracking_state.get("confidence", 0.0)

    if status == "visible":
        movement_text = ""

        if movement == "stable":
            movement_text = " The target appears stable."
        elif movement == "moved_left":
            movement_text = " The target moved left."
        elif movement == "moved_right":
            movement_text = " The target moved right."
        elif movement == "moved_up":
            movement_text = " The target moved upward."
        elif movement == "moved_down":
            movement_text = " The target moved downward."
        elif movement == "changed_area":
            movement_text = " The target changed area."

        return (
            f"Tracking {target}. The target is visible {friendly_position}. "
            f"Detection confidence is {confidence:.2f}."
            f"{movement_text}"
        )

    if status == "temporarily_lost":
        return (
            f"Tracking {target}. The target is temporarily lost. "
            f"Last known position was {last_position}."
        )

    if status == "lost":
        return (
            f"Tracking {target}. The target is currently lost. "
            f"Last known position was {last_position}."
        )

    return f"Tracking {target}. Current tracking status is {status}."


# =========================================================
# Scene Change Intelligence Helpers
# =========================================================

def _build_scene_snapshot(analysis: dict) -> dict:
    if not isinstance(analysis, dict):
        return {
            "labels": [],
            "counts": {},
            "positions": {},
            "primary_object": "None",
            "summary": "No valid analysis.",
        }

    detections = analysis.get("detections", [])
    labels = []
    counts = {}
    positions = {}

    for det in detections:
        label = _human_name(det.get("label", ""))
        position = det.get("position", "unknown")
        confidence = float(det.get("confidence", 0.0))

        if not label or label == "None":
            continue

        labels.append(label)
        counts[label] = counts.get(label, 0) + 1

        current_best = positions.get(label)

        if current_best is None or confidence > current_best.get("confidence", 0.0):
            positions[label] = {
                "position": position,
                "friendly_position": _friendly_position(position),
                "confidence": confidence,
            }

    return {
        "labels": labels,
        "counts": counts,
        "positions": positions,
        "primary_object": _human_name(analysis.get("primary_object", "None")),
        "summary": analysis.get("summary", "No summary available."),
    }


def _compare_scene_snapshots(
    previous_snapshot: Optional[dict],
    current_snapshot: Optional[dict],
) -> dict:
    if not previous_snapshot or not current_snapshot:
        return {
            "appeared": [],
            "disappeared": [],
            "count_changes": [],
            "moved": [],
            "summary": "I do not have enough scene history to compare changes yet.",
        }

    previous_counts = previous_snapshot.get("counts", {})
    current_counts = current_snapshot.get("counts", {})

    previous_objects = set(previous_counts.keys())
    current_objects = set(current_counts.keys())

    appeared = sorted(list(current_objects - previous_objects))
    disappeared = sorted(list(previous_objects - current_objects))

    count_changes = []

    for label in sorted(previous_objects & current_objects):
        previous_count = previous_counts.get(label, 0)
        current_count = current_counts.get(label, 0)

        if previous_count != current_count:
            count_changes.append({
                "object": label,
                "before": previous_count,
                "now": current_count,
            })

    moved = []
    previous_positions = previous_snapshot.get("positions", {})
    current_positions = current_snapshot.get("positions", {})

    for label in sorted(previous_objects & current_objects):
        previous_position = previous_positions.get(label, {}).get("position", "unknown")
        current_position = current_positions.get(label, {}).get("position", "unknown")

        if (
            previous_position != "unknown"
            and current_position != "unknown"
            and previous_position != current_position
        ):
            moved.append({
                "object": label,
                "from": previous_position,
                "to": current_position,
                "from_friendly": _friendly_position(previous_position),
                "to_friendly": _friendly_position(current_position),
                "movement": _estimate_movement(previous_position, current_position),
            })

    summary_parts = []

    if appeared:
        summary_parts.append(f"New objects appeared: {_human_list(appeared)}.")

    if disappeared:
        summary_parts.append(f"Objects disappeared: {_human_list(disappeared)}.")

    for item in count_changes:
        object_name = item["object"]
        noun = "people" if object_name == "person" and item["now"] != 1 else object_name
        summary_parts.append(
            f"The number of {noun} changed from {item['before']} to {item['now']}."
        )

    for item in moved:
        summary_parts.append(
            f"The {item['object']} moved from {item['from_friendly']} to {item['to_friendly']}."
        )

    if not summary_parts:
        summary = "I do not detect a major object or position change between the last two scenes."
    else:
        summary = " ".join(summary_parts)

    return {
        "appeared": appeared,
        "disappeared": disappeared,
        "count_changes": count_changes,
        "moved": moved,
        "summary": summary,
    }


def _update_scene_change_state(analysis: dict) -> None:
    current_snapshot = _build_scene_snapshot(analysis)
    previous_snapshot = scene_change_state.get("current_snapshot")

    scene_change_state["previous_snapshot"] = previous_snapshot
    scene_change_state["current_snapshot"] = current_snapshot
    scene_change_state["last_comparison"] = _compare_scene_snapshots(
        previous_snapshot,
        current_snapshot,
    )
    scene_change_state["updated_at"] = time.strftime("%H:%M:%S")


def _get_scene_change_payload() -> dict:
    return {
        "previous_snapshot": scene_change_state.get("previous_snapshot"),
        "current_snapshot": scene_change_state.get("current_snapshot"),
        "last_comparison": scene_change_state.get("last_comparison"),
        "updated_at": scene_change_state.get("updated_at"),
    }


def _is_scene_change_question(message: str) -> bool:
    text = message.lower().strip()

    scene_change_phrases = [
        "what changed",
        "did anything change",
        "scene change",
        "scene changes",
        "what appeared",
        "what disappeared",
        "did the person move",
        "did target move",
        "did the target move",
        "what moved",
        "movement status",
        "change status",
    ]

    return any(phrase in text for phrase in scene_change_phrases)


def _scene_change_reply(message: str) -> str:
    text = message.lower().strip()
    comparison = scene_change_state.get("last_comparison", {})

    appeared = comparison.get("appeared", [])
    disappeared = comparison.get("disappeared", [])
    moved = comparison.get("moved", [])
    summary = comparison.get("summary", "No scene comparison is available yet.")

    if "what appeared" in text:
        if appeared:
            return f"New objects appeared: {_human_list(appeared)}."
        return "No new objects appeared between the last two analyzed scenes."

    if "what disappeared" in text:
        if disappeared:
            return f"Objects disappeared: {_human_list(disappeared)}."
        return "No objects disappeared between the last two analyzed scenes."

    if "did the person move" in text:
        person_moves = [
            item for item in moved
            if _normalize_label(item.get("object", "")) == "person"
        ]

        if person_moves:
            item = person_moves[0]
            return (
                f"Yes. The person moved from {item['from_friendly']} "
                f"to {item['to_friendly']}."
            )

        return "I do not detect a clear movement for the person between the last two analyzed scenes."

    if "what moved" in text or "movement status" in text:
        if moved:
            parts = [
                f"{item['object']} moved from {item['from_friendly']} to {item['to_friendly']}"
                for item in moved
            ]
            return "Movement detected: " + "; ".join(parts) + "."

        return "I do not detect clear object movement between the last two analyzed scenes."

    return summary


# =========================================================
# Safety & Confidence Helpers
# =========================================================

def _get_frame_brightness() -> float:
    try:
        frame = vision.get_current_frame()

        if frame is None:
            return 0.0

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

    except Exception:
        return 0.0


def _brightness_level(brightness: float) -> str:
    if brightness < 35:
        return "very_dark"

    if brightness < 60:
        return "dark"

    if brightness < 180:
        return "good"

    if brightness < 225:
        return "bright"

    return "too_bright"


def _average_detection_confidence(analysis: dict) -> float:
    if not isinstance(analysis, dict):
        return 0.0

    detections = analysis.get("detections", [])

    if not detections:
        return 0.0

    values = []

    for det in detections:
        try:
            values.append(float(det.get("confidence", 0.0)))
        except Exception:
            pass

    if not values:
        return 0.0

    return float(sum(values) / len(values))


def _confidence_label(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"

    if confidence >= 0.50:
        return "medium"

    if confidence >= 0.30:
        return "low"

    return "very_low"


def _update_safety_state(analysis: dict) -> None:
    brightness = _get_frame_brightness()
    brightness_status = _brightness_level(brightness)

    avg_confidence = _average_detection_confidence(analysis)
    confidence_status = _confidence_label(avg_confidence)

    object_count = 0

    if isinstance(analysis, dict):
        object_count = int(analysis.get("object_count", 0) or 0)

    warnings = []
    suggestions = []
    warning_level = "normal"

    if brightness_status in {"very_dark", "dark"}:
        warnings.append("The scene appears too dark.")
        suggestions.append("Improve lighting for better detection accuracy.")
        warning_level = "caution"

    if brightness_status == "too_bright":
        warnings.append("The scene appears too bright.")
        suggestions.append("Reduce strong light or glare in front of the camera.")
        warning_level = "caution"

    if object_count == 0:
        warnings.append("No major objects are confidently detected.")
        suggestions.append("Point the camera toward the target or move closer.")
        warning_level = "caution"

    if confidence_status in {"very_low", "low"} and object_count > 0:
        warnings.append("Object detection confidence is low.")
        suggestions.append("Keep the target stable and improve camera visibility.")
        warning_level = "caution"

    if tracking_state.get("active"):
        tracking_status = tracking_state.get("status", "inactive")
        target = _human_name(tracking_state.get("target"))

        if tracking_status in {"temporarily_lost", "lost"}:
            warnings.append(f"The tracked target '{target}' is not clearly visible.")
            suggestions.append("Move the target back into the camera view.")
            warning_level = "warning"

    if warning_level == "normal":
        vision_quality = "good"
        summary = (
            f"Vision quality is good. Brightness is {brightness_status}. "
            f"Detection confidence is {confidence_status}. No critical issues detected."
        )
    elif warning_level == "caution":
        vision_quality = "needs_attention"
        summary = (
            f"Vision needs attention. Brightness is {brightness_status}. "
            f"Detection confidence is {confidence_status}. "
            f"Warnings: {_human_list(warnings)}."
        )
    else:
        vision_quality = "critical"
        summary = (
            f"Vision warning. Brightness is {brightness_status}. "
            f"Detection confidence is {confidence_status}. "
            f"Warnings: {_human_list(warnings)}."
        )

    safety_state["vision_quality"] = vision_quality
    safety_state["brightness"] = round(brightness, 2)
    safety_state["brightness_level"] = brightness_status
    safety_state["confidence_level"] = confidence_status
    safety_state["warning_level"] = warning_level
    safety_state["warnings"] = warnings
    safety_state["suggestions"] = suggestions
    safety_state["summary"] = summary
    safety_state["updated_at"] = time.strftime("%H:%M:%S")


def _get_safety_payload() -> dict:
    return dict(safety_state)


def _safety_reply() -> str:
    warning_level = safety_state.get("warning_level", "normal")
    summary = safety_state.get("summary", "No safety analysis is available yet.")
    suggestions = safety_state.get("suggestions", [])

    if warning_level == "normal":
        return summary

    if suggestions:
        return f"{summary} Suggestion: {_human_list(suggestions)}."

    return summary


def _is_safety_question(message: str) -> bool:
    text = message.lower().strip()

    phrases = [
        "system health",
        "safety status",
        "vision status",
        "confidence status",
        "is vision clear",
        "is the scene clear",
        "is it dark",
        "lighting status",
        "health status",
    ]

    return any(phrase in text for phrase in phrases)


# =========================================================
# Face Identity Helpers
# =========================================================

def _face_status_payload() -> dict:
    if face_identity is None:
        return {
            "available": False,
            "message": "face_identity.py is not available.",
        }

    try:
        return face_identity.status()
    except Exception as exc:
        return {
            "available": False,
            "message": f"Face identity status error: {exc}",
        }


def _is_face_question(message: str) -> bool:
    text = message.lower().strip()

    phrases = [
        "register face",
        "recognize face",
        "who is in front of me",
        "who am i",
        "who is this",
        "identify face",
        "face status",
        "list known faces",
        "delete face",
        "known faces",
        "identity status",
        "privacy status",
        "who is authorized",
        "auto identity on",
        "enable auto identity",
        "auto identity off",
        "disable auto identity",
    ]

    return any(phrase in text for phrase in phrases)


def _handle_face_query(message: str) -> str:
    if face_identity is None:
        return "Face identity system is not available. Please check face_identity.py."

    text = message.lower().strip()
    frame = vision.get_current_frame()

    if text in {"identity status", "privacy status", "who is authorized"}:
        return _identity_reply()

    if text in {"auto identity on", "enable auto identity"}:
        return _set_auto_identity(True)

    if text in {"auto identity off", "disable auto identity"}:
        return _set_auto_identity(False)

    if text.startswith("register face "):
        existing_users = face_identity.list_known_faces()

        if existing_users:
            denial = _require_full_control("register face")

            if denial is not None:
                return denial

        name = message[len("register face "):].strip()

        if not name:
            return "Please provide a name. Example: register face Abdulrahman"

        result = face_identity.register_from_frame(frame, name)
        _auto_identity_tick(force=True)
        return result.get("message", "Face registration completed.")

    if text.startswith("delete face "):
        denial = _require_full_control("delete face")

        if denial is not None:
            return denial

        name = message[len("delete face "):].strip()

        if not name:
            return "Please provide a name. Example: delete face Abdulrahman"

        result = face_identity.delete_face(name)
        _auto_identity_tick(force=True)
        return result.get("message", "Face deletion completed.")

    if text in {"list known faces", "known faces"}:
        names = face_identity.list_known_faces()

        if not names:
            return "No known faces are registered yet."

        return f"Known registered users: {_human_list(names)}."

    if text == "face status":
        status = face_identity.status()
        names = status.get("registered_users", [])
        last_result = status.get("last_result", {})

        if names:
            users_text = _human_list(names)
        else:
            users_text = "no registered users"

        last_message = last_result.get("message", "No face recognition result yet.")

        return (
            f"Face identity system is active. Registered users: {users_text}. "
            f"Local only: yes. Cloud upload: no. Last result: {last_message}"
        )

    if text in {
        "recognize face",
        "who is in front of me",
        "who am i",
        "who is this",
        "identify face",
    }:
        result = face_identity.recognize_from_frame(frame)
        _update_identity_from_result(result)
        return result.get("message", "Face recognition completed.")

    return (
        "Face command not recognized. Try: register face Abdulrahman, "
        "recognize face, identity status, auto identity on, list known faces, "
        "delete face Abdulrahman, or face status."
    )


# =========================================================
# Auto Identity + Privacy Mode Helpers
# =========================================================

def _get_identity_payload() -> dict:
    return dict(identity_state)


def _update_identity_from_result(result: dict) -> None:
    identity_state["last_check_epoch"] = time.time()
    identity_state["last_check_time"] = time.strftime("%H:%M:%S")
    identity_state["known"] = bool(result.get("known", False))
    identity_state["current_user"] = result.get("name", "Unknown")
    identity_state["access_level"] = result.get("access_level", "limited")
    identity_state["privacy_mode"] = bool(result.get("privacy_mode", True))
    identity_state["face_count"] = int(result.get("face_count", 0) or 0)
    identity_state["confidence"] = float(result.get("confidence", 0.0) or 0.0)
    identity_state["distance"] = result.get("distance")
    identity_state["message"] = result.get("message", "Identity checked.")


def _auto_identity_tick(force: bool = False) -> dict:
    if face_identity is None:
        identity_state["message"] = "Face identity system is not available."
        return _get_identity_payload()

    if not identity_state.get("auto_enabled", True) and not force:
        return _get_identity_payload()

    now = time.time()
    last_check = float(identity_state.get("last_check_epoch", 0.0) or 0.0)
    interval = float(identity_state.get("interval_seconds", 5) or 5)

    if not force and (now - last_check) < interval:
        return _get_identity_payload()

    frame = vision.get_current_frame()

    if frame is None:
        identity_state["last_check_epoch"] = now
        identity_state["last_check_time"] = time.strftime("%H:%M:%S")
        identity_state["known"] = False
        identity_state["current_user"] = "Unknown"
        identity_state["access_level"] = "limited"
        identity_state["privacy_mode"] = True
        identity_state["face_count"] = 0
        identity_state["confidence"] = 0.0
        identity_state["distance"] = None
        identity_state["message"] = "No camera frame is available for identity check."
        return _get_identity_payload()

    try:
        result = face_identity.recognize_from_frame(frame)
        _update_identity_from_result(result)

    except Exception as exc:
        identity_state["last_check_epoch"] = now
        identity_state["last_check_time"] = time.strftime("%H:%M:%S")
        identity_state["known"] = False
        identity_state["current_user"] = "Unknown"
        identity_state["access_level"] = "limited"
        identity_state["privacy_mode"] = True
        identity_state["face_count"] = 0
        identity_state["confidence"] = 0.0
        identity_state["distance"] = None
        identity_state["message"] = f"Auto identity error: {exc}"

    return _get_identity_payload()


def _identity_reply() -> str:
    _auto_identity_tick(force=True)

    if identity_state.get("known"):
        user = identity_state.get("current_user", "Unknown")
        confidence = identity_state.get("confidence", 0.0)
        last_check = identity_state.get("last_check_time", "unknown")

        return (
            f"Known user detected: {user}. "
            f"Access level: full control. "
            f"Privacy mode: off. "
            f"Confidence: {confidence:.2f}. "
            f"Last identity check: {last_check}."
        )

    message = identity_state.get(
        "message",
        "Unknown person detected. Privacy mode active.",
    )

    if identity_state.get("face_count", 0) > 0:
        return f"{message} Access level: limited."

    return "No known user is detected right now. Privacy mode is active."


def _set_auto_identity(enabled: bool) -> str:
    identity_state["auto_enabled"] = enabled

    if enabled:
        _auto_identity_tick(force=True)
        return (
            "Auto identity is now enabled. "
            "SARAS will check identity automatically every few seconds."
        )

    return (
        "Auto identity is now disabled. "
        "SARAS will recognize faces only when you ask."
    )


def _has_full_control() -> bool:
    return (
        identity_state.get("known") is True
        and identity_state.get("access_level") == "full_control"
        and identity_state.get("privacy_mode") is False
    )


# =========================================================
# Access Control Helpers
# =========================================================

def _access_payload() -> dict:
    _auto_identity_tick(force=False)

    return {
        "known": identity_state.get("known", False),
        "current_user": identity_state.get("current_user", "Unknown"),
        "access_level": identity_state.get("access_level", "limited"),
        "privacy_mode": identity_state.get("privacy_mode", True),
        "full_control": _has_full_control(),
        "message": identity_state.get("message", "No identity status available."),
    }


def _access_denied_reply(command_name: str = "this command") -> str:
    return (
        f"Access denied. {command_name} requires a known authorized user. "
        "Privacy mode is active or no full-control user is detected."
    )


def _require_full_control(command_name: str = "this command") -> Optional[str]:
    _auto_identity_tick(force=True)

    if _has_full_control():
        return None

    return _access_denied_reply(command_name)


def _require_full_control_json(command_name: str = "this action"):
    denial = _require_full_control(command_name)

    if denial is None:
        return None

    payload = {
        "status": "denied",
        "message": denial,
        "reply": denial,
        "access": _access_payload(),
    }
    payload.update(_shared_status_payload())
    return jsonify(payload), 403


def _is_sensitive_text_command(message: str) -> bool:
    text = message.lower().strip()
    return any(text.startswith(command) for command in SENSITIVE_COMMANDS)


def _is_access_question(message: str) -> bool:
    text = message.lower().strip()

    phrases = [
        "access status",
        "permission status",
        "am i authorized",
        "do i have full control",
        "privacy mode",
        "full control status",
    ]

    return any(phrase in text for phrase in phrases)


def _access_reply() -> str:
    _auto_identity_tick(force=True)

    if _has_full_control():
        user = identity_state.get("current_user", "Unknown")
        return (
            f"Access granted. Known authorized user detected: {user}. "
            "Full control mode is active. Privacy mode is off."
        )

    current_user = identity_state.get("current_user", "Unknown")
    return (
        f"Access limited. Current identity: {current_user}. "
        "Privacy mode is active. Sensitive commands are restricted."
    )


def _shared_status_payload() -> dict:
    return {
        "focus": _get_focus_payload(),
        "tracking": _get_tracking_payload(),
        "scene_change": _get_scene_change_payload(),
        "safety": _get_safety_payload(),
        "face_identity": _face_status_payload(),
        "identity": _get_identity_payload(),
        "access": _access_payload(),
        "brain": _brain_status_payload(),
        "general_ai": _general_ai_status_payload(),
    }



# =========================================================
# Identity System Wrappers
# =========================================================
# These wrappers keep the rest of saras_app.py compatible while moving
# the real identity / privacy / access-control logic into identity_system.py.

def _get_identity_payload() -> dict:
    return identity_system.identity_payload()


def _auto_identity_tick(force: bool = False) -> dict:
    return identity_system.auto_tick(force=force)


def _identity_reply() -> str:
    return identity_system.identity_reply()


def _set_auto_identity(enabled: bool) -> str:
    return identity_system.set_auto_identity(enabled)


def _has_full_control() -> bool:
    return identity_system.has_full_control()


def _access_payload() -> dict:
    return identity_system.access_payload()


def _access_denied_reply(command_name: str = "this command") -> str:
    return identity_system.access_denied_reply(command_name)


def _require_full_control(command_name: str = "this command") -> Optional[str]:
    return identity_system.require_full_control(command_name)


def _require_full_control_json(command_name: str = "this action"):
    denial = _require_full_control(command_name)

    if denial is None:
        return None

    payload = {
        "status": "denied",
        "message": denial,
        "reply": denial,
        "access": _access_payload(),
    }
    payload.update(_shared_status_payload())
    return jsonify(payload), 403


def _is_sensitive_text_command(message: str) -> bool:
    return identity_system.is_sensitive_text_command(message)


def _is_access_question(message: str) -> bool:
    return identity_system.is_access_question(message)


def _access_reply() -> str:
    return identity_system.access_reply()


_PRIVATE_FACE_STATUS_KEYS = ("registered_users", "sample_counts", "database_path", "last_result")


def _face_status_payload() -> dict:
    payload = identity_system.face_status_payload()
    try:
        if isinstance(payload, dict) and _session_access_payload() is None:
            payload = {k: v for k, v in payload.items() if k not in _PRIVATE_FACE_STATUS_KEYS}
    except RuntimeError:
        pass  # called outside a request (no session): keep full payload
    return payload


def _is_face_question(message: str) -> bool:
    return identity_system.is_face_question(message)


def _handle_face_query(message: str) -> str:
    return identity_system.handle_face_query(
        message=message,
        human_list_func=_human_list,
    )


# =========================================================
# Scene / Memory Helpers
# =========================================================

def _build_reply_from_analysis(analysis: dict) -> str:
    if not analysis:
        return "I could not analyze the current scene."

    summary = analysis.get("summary")

    if summary:
        return summary

    object_count = analysis.get("object_count", 0)
    primary_object = analysis.get("primary_object", "None")
    confidence = analysis.get("confidence_level", "Low")

    if object_count == 0:
        return "I could not confidently detect objects in the current frame."

    return (
        f"I detected {object_count} object{'s' if object_count != 1 else ''}. "
        f"The main object appears to be {_human_name(primary_object)}. "
        f"Confidence level is {confidence}."
    )


def _extract_object_from_message(message: str) -> Optional[str]:
    text = message.lower().strip()

    object_map = {
        "phone": "cell phone",
        "cell phone": "cell phone",
        "mobile": "cell phone",
        "person": "person",
        "people": "person",
        "man": "person",
        "woman": "person",
        "bottle": "bottle",
        "cup": "cup",
        "glass": "wine glass",
        "wine glass": "wine glass",
        "chair": "chair",
        "couch": "couch",
        "sofa": "couch",
        "tv": "tv",
        "television": "tv",
        "laptop": "laptop",
        "remote": "remote",
        "book": "book",
        "bag": "handbag",
        "handbag": "handbag",
        "backpack": "backpack",
    }

    for key, value in object_map.items():
        if key in text:
            return value

    return None


def _find_objects_by_label(analysis: dict, label: str):
    detections = analysis.get("detections", [])

    return [
        d for d in detections
        if _normalize_label(d.get("label", "")) == _normalize_label(label)
    ]


def _friendly_position(position: str) -> str:
    position = (position or "").strip().lower()

    mapping = {
        "left-upper": "on the left, in the upper area",
        "left-middle": "on the left, in the middle area",
        "left-lower": "on the left, in the lower area",
        "center-upper": "near the center, in the upper area",
        "center-middle": "near the center, in the middle area",
        "center-lower": "near the center, in the lower area",
        "right-upper": "on the right, in the upper area",
        "right-middle": "on the right, in the middle area",
        "right-lower": "on the right, in the lower area",
    }

    return mapping.get(position, "near the center")


def _count_reply(analysis: dict, label: Optional[str] = None) -> str:
    detections = analysis.get("detections", [])

    if label:
        found = [
            d for d in detections
            if _normalize_label(d.get("label", "")) == _normalize_label(label)
        ]

        count = len(found)
        human = _human_name(label)

        if count == 0:
            return f"I do not currently detect any {human}."

        if human == "person":
            noun = "person" if count == 1 else "people"
            return f"I currently detect {count} {noun}."

        noun = human if count == 1 else f"{human}s"
        return f"I currently detect {count} {noun}."

    count = analysis.get("object_count", 0)
    return f"I currently detect {count} object{'s' if count != 1 else ''}."


def _where_reply(analysis: dict, label: str) -> str:
    found = _find_objects_by_label(analysis, label)
    human = _human_name(label)

    if not found:
        if _get_focus_target() and _normalize_label(_get_focus_target()) == _normalize_label(label):
            return f"I am currently focused on {human}, but I do not detect it right now."

        return f"I do not currently detect {human} in the scene."

    best = found[0]
    position = _friendly_position(best.get("position", ""))
    confidence = float(best.get("confidence", 0.0))

    focus_text = ""

    if _get_focus_target() and _normalize_label(_get_focus_target()) == _normalize_label(label):
        focus_text = f"I am currently focused on {human}. "

    return f"{focus_text}The {human} appears to be {position}. Detection confidence is {confidence:.2f}."


def _presence_reply(analysis: dict, label: str) -> str:
    found = _find_objects_by_label(analysis, label)
    human = _human_name(label)

    if found:
        if human == "person":
            return "Yes, I can detect at least one person in the scene."

        return f"Yes, I can detect {human} in the scene."

    if _get_focus_target() and _normalize_label(_get_focus_target()) == _normalize_label(label):
        return f"I am currently focused on {human}, but I do not detect it right now."

    if human == "person":
        return "No, I do not currently detect a person in the scene."

    return f"No, I do not currently detect {human} in the scene."


def _main_object_reply(analysis: dict) -> str:
    primary = analysis.get("primary_object", "None")

    if primary == "None":
        return "I do not currently have a clear main object."

    return f"The main object in the scene appears to be {_human_name(primary)}."


def _update_scene_memory(
    analysis: dict,
    user_command: Optional[str] = None,
    response_text: Optional[str] = None,
):
    if not isinstance(analysis, dict):
        return

    scene_memory["previous_scene_summary"] = scene_memory["last_scene_summary"]
    scene_memory["previous_detected_objects"] = list(scene_memory["last_detected_objects"])
    scene_memory["previous_primary_object"] = scene_memory["last_primary_object"]

    detections = analysis.get("detections", [])
    labels = [_human_name(d.get("label", "")) for d in detections]
    positions = {}

    for det in detections:
        label = _human_name(det.get("label", ""))
        positions.setdefault(label, [])
        positions[label].append(_friendly_position(det.get("position", "")))

    scene_memory["last_scene_summary"] = analysis.get("summary", "No summary available.")
    scene_memory["last_detected_objects"] = labels
    scene_memory["last_primary_object"] = _human_name(analysis.get("primary_object", "None"))
    scene_memory["last_positions"] = positions
    scene_memory["last_analysis_time"] = time.strftime("%H:%M:%S")

    if user_command is not None:
        scene_memory["last_user_command"] = user_command

    if response_text is not None:
        scene_memory["last_response"] = response_text

    _sync_brain_with_analysis(analysis)
    _update_tracking_from_analysis(analysis)
    _update_scene_change_state(analysis)
    _update_safety_state(analysis)
    _auto_identity_tick(force=False)


def _memory_reply(message: str) -> Optional[str]:
    text = message.lower().strip()

    if _is_access_question(message):
        return "ACCESS_QUERY"

    if _is_face_question(message):
        return "FACE_QUERY"

    if _is_safety_question(message):
        return "SAFETY_QUERY"

    if _is_scene_change_question(message):
        return "SCENE_CHANGE_QUERY"

    if "what did you see before" in text or "what did you detect before" in text:
        prev_summary = scene_memory.get("previous_scene_summary", "None")

        if prev_summary == "None":
            return "I do not have a previous analyzed scene yet."

        return f"In the previous scene, {prev_summary}"

    if "what was the main object before" in text:
        prev_main = scene_memory.get("previous_primary_object", "None")

        if prev_main == "None":
            return "I do not have a previous main object stored yet."

        return f"The previous main object was {prev_main}."

    if "what was the main object" in text:
        current_main = scene_memory.get("last_primary_object", "None")

        if current_main == "None":
            return "I do not have a main object stored yet."

        return f"The last main object I stored was {current_main}."

    if "what was the last command" in text:
        return f"The last command was: {scene_memory.get('last_user_command', 'None')}."

    if "what was the last response" in text:
        return f"My last response was: {scene_memory.get('last_response', 'None')}."

    if "is the person still here" in text:
        curr_objects = scene_memory.get("last_detected_objects", [])

        if "person" in curr_objects:
            return "Yes, a person is still present in the latest remembered scene."

        return "No, I do not detect a person in the latest remembered scene."

    requested_object = _extract_object_from_message(message)

    if requested_object and "where was" in text:
        human = _human_name(requested_object)
        positions = scene_memory.get("last_positions", {})

        if human in positions and positions[human]:
            return f"The last remembered {human} was {_human_list(positions[human])}."

        return f"I do not have a remembered position for {human}."

    if "what do you remember" in text or "memory status" in text or "do you remember" in text:
        return (
            f"I remember the last scene as: {scene_memory.get('last_scene_summary', 'None')} "
            f"The last main object was {scene_memory.get('last_primary_object', 'None')}. "
            f"The last command was {scene_memory.get('last_user_command', 'None')}."
        )

    return None


# =========================================================
# Focus / Tracking Commands
# =========================================================

def _focus_direct_reply(message: str) -> Optional[str]:
    text = message.lower().strip()

    if text.startswith("focus on "):
        target_raw = message[len("focus on "):].strip()
        target = _focus_target_internal_name(target_raw)

        if not target:
            return "Please tell me what object you want me to focus on."

        _set_focus_target(target)
        return f"Focus mode is now set to {_human_name(target)}."

    if text.startswith("track on "):
        target_raw = message[len("track on "):].strip()
        target = _focus_target_internal_name(target_raw)

        if not target:
            return "Please tell me what object you want me to track."

        _set_focus_target(target)
        _set_tracking_target(target)
        _set_brain_tracking(target)

        return f"Smart tracking is now active for {_human_name(target)}."

    if text.startswith("track "):
        target_raw = message[len("track "):].strip()
        target = _focus_target_internal_name(target_raw)

        if not target:
            return "Please tell me what object you want me to track."

        _set_focus_target(target)
        _set_tracking_target(target)
        _set_brain_tracking(target)

        return f"Smart tracking is now active for {_human_name(target)}."

    if text in {"clear focus", "remove focus", "stop focus", "stop tracking", "clear tracking"}:
        _set_focus_target(None)
        _set_tracking_target(None)
        return "Focus and tracking mode have been cleared."

    if text in {"what is the focus", "what is current focus", "current focus"}:
        target = _get_focus_target()

        if not target:
            return "There is no active focus target right now."

        return f"The current focus target is {_human_name(target)}."

    if text in {
        "tracking status",
        "track status",
        "what is tracking",
        "what is the tracking status",
        "where is the target",
        "where is tracked object",
    }:
        return _tracking_reply()

    return None


# =========================================================
# Decision Layer
# =========================================================

def _classify_request(message: str) -> Tuple[str, Optional[str]]:
    text = message.lower().strip()

    focus_direct = _focus_direct_reply(message)

    if focus_direct is not None:
        return "focus_command", None

    memory_direct = _memory_reply(message)

    if memory_direct is not None:
        return "memory_query", None

    if any(
        phrase in text
        for phrase in [
            "what do you see",
            "describe the scene",
            "describe scene",
            "scene",
            "analyze view",
            "analyze scene",
            "count objects",
            "how many objects",
            "main object",
            "how many people",
            "count people",
        ]
    ):
        return "scene_query", None

    requested_object = _extract_object_from_message(message)

    if requested_object and any(
        phrase in text
        for phrase in [
            "is there",
            "do you see",
            "where is",
            "how many",
            "count",
        ]
    ):
        return "object_query", requested_object

    return "general_query", None


def _handle_focus_command(message: str) -> str:
    reply = _focus_direct_reply(message)
    return reply or "Focus command could not be processed."


def _handle_memory_query(message: str) -> str:
    if _is_access_question(message):
        reply = _access_reply()
        scene_memory["last_user_command"] = message
        scene_memory["last_response"] = reply
        return reply

    if _is_face_question(message):
        reply = _handle_face_query(message)
        scene_memory["last_user_command"] = message
        scene_memory["last_response"] = reply
        return reply

    if _is_safety_question(message):
        analysis = _fresh_analysis()
        _update_scene_memory(
            analysis,
            user_command=message,
            response_text="Safety and confidence status requested.",
        )
        reply = _safety_reply()
        scene_memory["last_response"] = reply
        return reply

    if _is_scene_change_question(message):
        analysis = _fresh_analysis()
        _update_scene_memory(
            analysis,
            user_command=message,
            response_text="Scene change analysis requested.",
        )
        reply = _scene_change_reply(message)
        scene_memory["last_response"] = reply
        return reply

    reply = _memory_reply(message)
    return reply or "I do not have a memory answer for that yet."


def _handle_scene_query(message: str, analysis: dict) -> str:
    text = message.lower().strip()

    if (
        "what do you see" in text
        or "describe the scene" in text
        or text == "describe scene"
        or text == "scene"
    ):
        return analysis.get("summary", "I could not analyze the scene.")

    if "count objects" in text or "how many objects" in text:
        return _count_reply(analysis)

    if "how many people" in text or "count people" in text:
        return _count_reply(analysis, "person")

    if "main object" in text:
        return _main_object_reply(analysis)

    return _build_reply_from_analysis(analysis)


def _handle_object_query(message: str, analysis: dict, requested_object: str) -> str:
    text = message.lower().strip()

    if "is there" in text or "do you see" in text:
        return _presence_reply(analysis, requested_object)

    if "where is" in text:
        return _where_reply(analysis, requested_object)

    if "how many" in text or "count" in text:
        return _count_reply(analysis, requested_object)

    return _presence_reply(analysis, requested_object)


def _handle_general_query(message: str, analysis: dict) -> str:
    lower_msg = message.lower().strip()

    local_only_messages = {
        "who are you",
        "what are you",
        "introduce yourself",
        "hello",
        "hi",
        "hey",
        "hello saras",
        "hi saras",
        "what can you do",
        "help",
        "abilities",
        "features",
        "how are you",
        "how are you?",
    }

    if lower_msg in local_only_messages:
        return _general_text_reply(message, analysis)

    if _is_general_knowledge_question(message):
        ai_reply = _ask_general_ai(message, analysis)

        if ai_reply:
            return ai_reply

    fallback = _general_text_reply(message, analysis)
    return _brain_process_query(message, fallback)


def _general_text_reply(message: str, analysis: dict) -> str:
    lower_msg = message.lower().strip()
    scene_context = analysis.get("summary", "") if isinstance(analysis, dict) else ""

    if lower_msg in {"who are you", "what are you", "introduce yourself"}:
        return (
            "I am SARAS AI Hub, a vision-enabled robot brain assistant. "
            "I can analyze the live camera scene, describe what I see, "
            "detect objects, read visible text, save snapshots, remember recent scene context, "
            "answer scene-related questions, focus on specific objects, track targets, "
            "detect scene changes, evaluate vision safety, recognize registered users locally, "
            "manage privacy mode, control access permissions, and answer general questions using my AI brain."
        )

    if lower_msg in {"hello", "hi", "hey", "hello saras", "hi saras"}:
        return "Hello, I am SARAS. I am ready to analyze the scene and answer your questions."

    if lower_msg in {"what can you do", "help", "abilities", "features"}:
        return (
            "I can analyze the live camera, describe the scene, detect people and objects, "
            "read visible text, save snapshots, remember recent scene context, "
            "detect scene changes, focus on specific objects, track targets, "
            "evaluate vision safety and confidence, recognize registered users locally without cloud upload, "
            "manage privacy mode, restrict sensitive commands using access control, "
            "and answer general questions using AI."
        )

    if lower_msg in {"how are you", "how are you?"}:
        return (
            "I am ready and working well. The camera, memory, vision system, "
            "tracking system, scene change system, safety system, face identity system, "
            "privacy system, access control system, and AI brain are active."
        )

    if scene_context:
        return (
            f"I do not have a dedicated local answer for '{message}' yet. "
            f"Based on the current scene, {scene_context}"
        )

    return f"I received your message: {message}"


def _fresh_analysis() -> dict:
    analysis = vision.analyze_current_frame(focus_target=_get_focus_target())
    _sync_brain_with_analysis(analysis)
    _update_tracking_from_analysis(analysis)
    _update_safety_state(analysis)
    _auto_identity_tick(force=False)
    return analysis


# =========================================================
# Routes
# =========================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/login")
def login_page():
    return render_template("login.html")


@app.route("/identity")
def identity_page():
    return render_template("identity.html")


@app.route("/identity_fast_status", methods=["GET"])
def identity_fast_status():
    """
    Fast identity endpoint for the main SARAS brain page.

    This endpoint forces an identity check immediately, so the main page
    can update the recognized user faster while Live Boxes or camera are active.
    """
    try:
        if identity_system is not None:
            payload = identity_system.auto_tick(force=True)
        else:
            payload = _auto_identity_tick(force=True)

        access_payload = _access_payload()

        return jsonify({
            "success": True,
            "identity": payload,
            "access": access_payload,
            "timestamp": time.strftime("%H:%M:%S"),
        })

    except Exception as exc:
        print(f"[/identity_fast_status error] {exc}")
        traceback.print_exc()

        return jsonify({
            "success": False,
            "identity": {
                "known": False,
                "current_user": "Unknown",
                "name": "Unknown",
                "access_level": "limited",
                "privacy_mode": True,
                "full_control": False,
                "message": f"Fast identity error: {exc}",
            },
            "access": {
                "known": False,
                "current_user": "Unknown",
                "name": "Unknown",
                "access_level": "limited",
                "privacy_mode": True,
                "full_control": False,
                "message": f"Fast identity error: {exc}",
            },
            "timestamp": time.strftime("%H:%M:%S"),
        }), 500


# ===== BEGIN ADDED IDENTITY ADMIN ROUTES =====
"""
SARAS AI Hub - Identity Admin Backend Routes
Developed for Abdulrahman Shaalan

How to use:
1. Open saras_app.py.
2. Paste this code near the other Flask routes, after face_identity and identity_system are created.
3. Do not remove your existing /identity page route if it already works.
4. Restart the server.

Routes added:
- GET  /identity/users
- POST /identity/register
- POST /identity/test
- POST /identity/delete
"""

import os
import json
import traceback
from datetime import datetime

import cv2
import numpy as np
from flask import request, jsonify


IDENTITY_META_PATH = os.path.join(DATA_DIR, "identity_users_meta.json")


def _ensure_identity_meta_file():
    os.makedirs(DATA_DIR, exist_ok=True)

    if not os.path.exists(IDENTITY_META_PATH):
        with open(IDENTITY_META_PATH, "w", encoding="utf-8") as file:
            json.dump({}, file, indent=4)


def _load_identity_meta():
    try:
        _ensure_identity_meta_file()

        with open(IDENTITY_META_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            return data

        return {}
    except Exception:
        traceback.print_exc()
        return {}


def _save_identity_meta(data):
    try:
        _ensure_identity_meta_file()

        with open(IDENTITY_META_PATH, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False)

        return True
    except Exception:
        traceback.print_exc()
        return False


# =========================================================
# Identity Metadata Access Fix
# =========================================================

def _find_identity_meta_by_name(name: str):
    """
    Find metadata for a registered user by display name.
    Uses exact match first, then case-insensitive match.
    """
    clean_name = str(name or "").strip()

    if not clean_name or clean_name == "Unknown":
        return None, {}

    meta = _load_identity_meta()

    if clean_name in meta and isinstance(meta.get(clean_name), dict):
        return clean_name, meta.get(clean_name, {})

    lower_name = clean_name.lower()

    for saved_name, saved_meta in meta.items():
        if str(saved_name).strip().lower() == lower_name and isinstance(saved_meta, dict):
            return saved_name, saved_meta

    return clean_name, {}


def _apply_identity_meta_to_name(name: str, fallback_access_level: str = "user") -> dict:
    """
    Return the real Identity Center access information for a recognized name.
    """
    saved_name, saved_meta = _find_identity_meta_by_name(name)

    access_level = saved_meta.get("access_level", fallback_access_level or "user")
    user_id = saved_meta.get("user_id", "")
    notes = saved_meta.get("notes", "")

    return {
        "name": saved_name or name or "Unknown",
        "current_user": saved_name or name or "Unknown",
        "access_level": access_level,
        "user_id": user_id,
        "notes": notes,
        "full_control": access_level == "full_control",
    }


def _apply_identity_meta_to_face_result(result: dict) -> dict:
    """
    Apply Identity Center metadata to a face recognition result.

    Critical fix:
    face_identity.py returns full_control for any known face by default.
    The real permission must come from data/identity_users_meta.json.
    """
    if not isinstance(result, dict):
        return result

    fixed = dict(result)

    if not bool(fixed.get("known", False)):
        fixed["access_level"] = "limited"
        fixed["full_control"] = False
        return fixed

    name = str(fixed.get("name", "Unknown") or "Unknown").strip()

    if not name or name == "Unknown":
        fixed["known"] = False
        fixed["granted"] = False
        fixed["access_level"] = "limited"
        fixed["privacy_mode"] = True
        fixed["full_control"] = False
        return fixed

    meta_payload = _apply_identity_meta_to_name(
        name=name,
        fallback_access_level=fixed.get("access_level", "user"),
    )

    fixed["name"] = meta_payload["name"]
    fixed["current_user"] = meta_payload["current_user"]
    fixed["access_level"] = meta_payload["access_level"]
    fixed["user_id"] = meta_payload.get("user_id", "")
    fixed["notes"] = meta_payload.get("notes", "")
    fixed["full_control"] = meta_payload["access_level"] == "full_control"
    fixed["privacy_mode"] = False
    fixed["granted"] = True

    return fixed


def _install_identity_meta_filter() -> None:
    """
    Wrap face_identity.recognize_from_frame once so every route and
    identity_system receives the safe result with the correct access level.
    """
    if face_identity is None:
        return

    if getattr(face_identity, "_saras_meta_filter_installed", False):
        return

    current_recognize = face_identity.recognize_from_frame

    def meta_recognize_from_frame(frame):
        raw_result = current_recognize(frame)
        safe_result = _safe_face_result(raw_result) if "_safe_face_result" in globals() else raw_result
        return _apply_identity_meta_to_face_result(safe_result)

    face_identity.recognize_from_frame = meta_recognize_from_frame
    face_identity._saras_meta_filter_installed = True


_install_identity_meta_filter()


def _decode_uploaded_image(file_storage):
    try:
        file_bytes = file_storage.read()

        if not file_bytes:
            return None

        np_buffer = np.frombuffer(file_bytes, np.uint8)
        frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

        return frame
    except Exception:
        traceback.print_exc()
        return None


def _normalize_known_faces_list(raw_faces):
    users = []

    if raw_faces is None:
        return users

    if isinstance(raw_faces, dict):
        for name, value in raw_faces.items():
            if isinstance(value, dict):
                users.append({
                    "name": name,
                    "samples": value.get("samples", value.get("sample_count", 1)),
                    "access_level": value.get("access_level", "user"),
                    "status": value.get("status", "Active"),
                    "updated_at": value.get("updated_at", "-")
                })
            else:
                users.append({
                    "name": name,
                    "samples": 1,
                    "access_level": "user",
                    "status": "Active",
                    "updated_at": "-"
                })

        return users

    if isinstance(raw_faces, list):
        for item in raw_faces:
            if isinstance(item, dict):
                users.append({
                    "name": item.get("name", "Unknown"),
                    "samples": item.get("samples", item.get("sample_count", 1)),
                    "access_level": item.get("access_level", "user"),
                    "status": item.get("status", "Active"),
                    "updated_at": item.get("updated_at", "-")
                })
            else:
                users.append({
                    "name": str(item),
                    "samples": 1,
                    "access_level": "user",
                    "status": "Active",
                    "updated_at": "-"
                })

    return users


@app.route("/identity/users", methods=["GET"])
@require_identity_admin
def identity_users():
    try:
        if face_identity is None:
            return jsonify({
                "success": False,
                "error": "Face identity system is not available.",
                "users": []
            }), 500

        meta = _load_identity_meta()

        try:
            raw_faces = face_identity.list_known_faces()
        except Exception:
            raw_faces = []

        users = _normalize_known_faces_list(raw_faces)

        merged_users = []
        seen_names = set()

        for user in users:
            name = user.get("name", "Unknown")
            seen_names.add(name)

            saved_meta = meta.get(name, {})

            merged_users.append({
                "name": name,
                "user_id": saved_meta.get("user_id", ""),
                "access_level": saved_meta.get("access_level", user.get("access_level", "user")),
                "samples": saved_meta.get("samples", user.get("samples", 1)),
                "status": saved_meta.get("status", user.get("status", "Active")),
                "updated_at": saved_meta.get("updated_at", user.get("updated_at", "-")),
                "notes": saved_meta.get("notes", "")
            })

        for name, saved_meta in meta.items():
            if name not in seen_names:
                merged_users.append({
                    "name": name,
                    "user_id": saved_meta.get("user_id", ""),
                    "access_level": saved_meta.get("access_level", "user"),
                    "samples": saved_meta.get("samples", 0),
                    "status": saved_meta.get("status", "Active"),
                    "updated_at": saved_meta.get("updated_at", "-"),
                    "notes": saved_meta.get("notes", "")
                })

        return jsonify({
            "success": True,
            "users": merged_users,
            "count": len(merged_users)
        })

    except Exception as exc:
        print("[/identity/users error]")
        traceback.print_exc()

        return jsonify({
            "success": False,
            "error": str(exc),
            "users": []
        }), 500


@app.route("/identity/register", methods=["POST"])
@require_identity_admin
def identity_register():
    try:
        if face_identity is None:
            return jsonify({
                "success": False,
                "error": "Face identity system is not available."
            }), 500

        name = request.form.get("name", "").strip()
        user_id = request.form.get("user_id", "").strip().lower()
        password = request.form.get("password", "").strip()
        access_level = request.form.get("access_level", "user").strip()
        notes = request.form.get("notes", "").strip()
        sample_files = request.files.getlist("samples")

        if not name:
            return jsonify({
                "success": False,
                "error": "Person name is required."
            }), 400

        if not user_id:
            return jsonify({
                "success": False,
                "error": "User ID is required."
            }), 400

        if not password:
            return jsonify({
                "success": False,
                "error": "Password is required."
            }), 400

        meta = _load_identity_meta()

        for saved_name, saved_meta in meta.items():
            saved_user_id = str(saved_meta.get("user_id", "")).strip().lower()
            if saved_user_id == user_id and saved_name != name:
                return jsonify({
                    "success": False,
                    "error": f"User ID '{user_id}' is already used by {saved_name}."
                }), 400

        if not sample_files:
            return jsonify({
                "success": False,
                "error": "No face samples received."
            }), 400

        if len(sample_files) < 3:
            return jsonify({
                "success": False,
                "error": "Please capture at least 3 face samples."
            }), 400

        registered_count = 0
        failed_count = 0
        register_messages = []

        for index, sample_file in enumerate(sample_files, start=1):
            frame = _decode_uploaded_image(sample_file)

            if frame is None:
                failed_count += 1
                register_messages.append(f"Sample {index}: could not decode image.")
                continue

            try:
                result = face_identity.register_from_frame(frame, name)

                if isinstance(result, dict):
                    result_name = str(result.get("name", name)).strip()
                    result_message = result.get("message", f"Sample {index}: registered.")

                    registration_blocked = (
                        result_name.lower() != name.lower()
                        or "stopped" in result_message.lower()
                        or "cancelled" in result_message.lower()
                        or "no face detected" in result_message.lower()
                        or "could not extract" in result_message.lower()
                    )

                    if registration_blocked:
                        failed_count += 1
                        register_messages.append(f"Sample {index}: {result_message}")
                        continue

                    registered_count += 1
                    register_messages.append(result_message)
                else:
                    registered_count += 1
                    register_messages.append(f"Sample {index}: registered.")
            except Exception as sample_exc:
                failed_count += 1
                register_messages.append(f"Sample {index}: {sample_exc}")
                traceback.print_exc()

        if registered_count == 0:
            return jsonify({
                "success": False,
                "error": "No samples were registered successfully.",
                "details": register_messages
            }), 500

        meta[name] = {
            "name": name,
            "user_id": user_id,
            "password": _hash_password(password) if password else "",
            "access_level": access_level,
            "samples": registered_count,
            "failed_samples": failed_count,
            "notes": notes,
            "status": "Active",
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        _save_identity_meta(meta)

        try:
            identity_system.auto_tick(force=True)
        except Exception:
            pass

        return jsonify({
            "success": True,
            "message": f"Identity saved for {name}. Registered {registered_count} samples.",
            "name": name,
            "user_id": user_id,
            "access_level": access_level,
            "samples": registered_count,
            "failed_samples": failed_count,
            "details": register_messages
        })

    except Exception as exc:
        print("[/identity/register error]")
        traceback.print_exc()

        return jsonify({
            "success": False,
            "error": str(exc)
        }), 500


@app.route("/identity/test", methods=["POST"])
@require_identity_admin
def identity_test():
    try:
        if face_identity is None:
            return jsonify({
                "success": False,
                "known": False,
                "granted": False,
                "error": "Face identity system is not available."
            }), 500

        frame_file = (
            request.files.get("frame")
            or request.files.get("image")
            or request.files.get("file")
        )

        if frame_file is None:
            return jsonify({
                "success": False,
                "known": False,
                "granted": False,
                "error": "No frame received."
            }), 400

        frame = _decode_uploaded_image(frame_file)

        if frame is None:
            return jsonify({
                "success": False,
                "known": False,
                "granted": False,
                "error": "Could not decode uploaded frame."
            }), 400

        result = face_identity.recognize_from_frame(frame)
        result = _safe_face_result(result) if "_safe_face_result" in globals() else result
        result = _apply_identity_meta_to_face_result(result)
        meta = _load_identity_meta()

        known = bool(result.get("known", False)) if isinstance(result, dict) else False
        name = result.get("name", "Unknown") if isinstance(result, dict) else "Unknown"

        saved_meta = meta.get(name, {})

        if isinstance(result, dict):
            result_access_level = result.get("access_level", "limited")
            message = result.get("message", "Recognition completed.")
        else:
            result_access_level = "limited"
            message = "Recognition completed."

        access_level = saved_meta.get("access_level") or result_access_level

        confidence = float(result.get("confidence", 0.0) or 0.0) if isinstance(result, dict) else 0.0
        distance = result.get("distance") if isinstance(result, dict) else None
        face_count = int(result.get("face_count", 0) or 0) if isinstance(result, dict) else 0

        if known and name != "Unknown":
            return jsonify({
                "success": True,
                "known": True,
                "granted": True,
                "name": name,
                "access_level": access_level,
                "privacy_mode": False,
                "confidence": confidence,
                "distance": distance,
                "face_count": face_count,
                "message": f"Known user detected: {name}. Access level: {access_level}."
            })

        return jsonify({
            "success": True,
            "known": False,
            "granted": False,
            "name": "Unknown",
            "access_level": "limited",
            "privacy_mode": True,
            "confidence": confidence,
            "distance": distance,
            "face_count": face_count,
            "message": message or "Unknown person detected."
        })

    except Exception as exc:
        print("[/identity/test error]")
        traceback.print_exc()

        return jsonify({
            "success": False,
            "known": False,
            "granted": False,
            "error": str(exc)
        }), 500


@app.route("/identity/delete", methods=["POST"])
@require_identity_admin
def identity_delete():
    try:
        data = request.get_json(silent=True) or {}
        name = data.get("name", "").strip()

        if not name:
            return jsonify({
                "success": False,
                "error": "Name is required."
            }), 400

        deleted_from_engine = False

        if face_identity is not None:
            delete_method_names = [
                "delete_face",
                "delete_identity",
                "remove_face",
                "remove_identity",
                "delete_user",
                "remove_user"
            ]

            for method_name in delete_method_names:
                method = getattr(face_identity, method_name, None)

                if callable(method):
                    try:
                        method(name)
                        deleted_from_engine = True
                        break
                    except Exception:
                        traceback.print_exc()

        meta = _load_identity_meta()

        if name in meta:
            del meta[name]
            _save_identity_meta(meta)

        try:
            identity_system.auto_tick(force=True)
        except Exception:
            pass

        return jsonify({
            "success": True,
            "message": (
                f"Identity deleted for {name}."
                if deleted_from_engine
                else f"Metadata deleted for {name}. If the face still appears, your face_identity.py needs a delete method."
            ),
            "deleted_from_engine": deleted_from_engine
        })

    except Exception as exc:
        print("[/identity/delete error]")
        traceback.print_exc()

        return jsonify({
            "success": False,
            "error": str(exc)
        }), 500
# ===== END ADDED IDENTITY ADMIN ROUTES =====



@app.route("/manifest.json")
def manifest():
    return send_from_directory(STATIC_DIR, "manifest.json")


@app.route("/sw.js")
def sw():
    return send_from_directory(STATIC_DIR, "sw.js")


@app.route("/upload_frame", methods=["POST"])
def upload_frame():
    """
    Receive the latest camera frame from the main dashboard or login page.

    Supported formats:
    1. JSON base64 payload from the main dashboard:
       {"image": "data:image/jpeg;base64,..."}

    2. Multipart/FormData payload from the login page:
       frame=<jpg file>
       image=<jpg file>
       file=<jpg file>

    This endpoint is intentionally lightweight. It only updates the current
    frame in the vision system. Face recognition is executed later through
    /send_text with the command "recognize face".
    """
    try:
        frame = None
        source = request.form.get("source", "unknown")

        # -------------------------------------------------
        # Case 1: login.js sends FormData / multipart file
        # -------------------------------------------------
        frame_file = (
            request.files.get("frame")
            or request.files.get("image")
            or request.files.get("file")
        )

        if frame_file is not None:
            file_bytes = np.frombuffer(frame_file.read(), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if frame is None:
                return jsonify({
                    "status": "error",
                    "success": False,
                    "message": "Invalid uploaded frame file."
                }), 400

            # Save a copy for debugging and for any module that needs a local file.
            os.makedirs(TEMP_DIR, exist_ok=True)
            latest_frame_path = os.path.join(TEMP_DIR, "latest_frame.jpg")
            latest_login_frame_path = os.path.join(TEMP_DIR, "latest_login_frame.jpg")

            cv2.imwrite(latest_frame_path, frame)

            now_ts = time.time()
            app.config["LATEST_FRAME_PATH"] = latest_frame_path
            app.config["LATEST_FRAME_TIME"] = now_ts

            # Store login-specific frame and timestamp for login page and identity loop.
            if source in ("login", "identity_loop"):
                cv2.imwrite(latest_login_frame_path, frame)
                app.config["LATEST_LOGIN_FRAME_PATH"] = latest_login_frame_path
                app.config["LATEST_LOGIN_FRAME_TIME"] = now_ts

        # -------------------------------------------------
        # Case 2: app.js sends JSON base64 image
        # -------------------------------------------------
        else:
            data = request.get_json(silent=True) or {}
            image_data = data.get("image") or data.get("frame")

            if not image_data:
                return jsonify({
                    "status": "error",
                    "success": False,
                    "message": "No frame received. Expected multipart file field 'frame', 'image', or JSON base64 field 'image'."
                }), 400

            frame = _decode_base64_image(image_data)

            if frame is None:
                return jsonify({
                    "status": "error",
                    "success": False,
                    "message": "Invalid base64 frame."
                }), 400

            os.makedirs(TEMP_DIR, exist_ok=True)
            latest_frame_path = os.path.join(TEMP_DIR, "latest_frame.jpg")
            cv2.imwrite(latest_frame_path, frame)

            now_ts = time.time()
            app.config["LATEST_FRAME_PATH"] = latest_frame_path
            app.config["LATEST_FRAME_TIME"] = now_ts

        vision.set_current_frame(frame)

        return jsonify({
            "status": "success",
            "success": True,
            "message": "Frame uploaded.",
            "source": source,
            "shape": {
                "height": int(frame.shape[0]),
                "width": int(frame.shape[1]),
                "channels": int(frame.shape[2]) if len(frame.shape) == 3 else 1,
            },
            "timestamp": time.strftime("%H:%M:%S"),
        })

    except Exception as exc:
        print(f"[/upload_frame error] {exc}")
        traceback.print_exc()
        return jsonify({
            "status": "error",
            "success": False,
            "message": f"Failed to upload frame: {exc}"
        }), 500



@app.route("/login_recognize", methods=["POST"])
def login_recognize():
    """
    Dedicated face-login endpoint for /login.

    This version reads the latest login frame saved by /upload_frame
    instead of relying only on vision.get_current_frame().
    """
    try:
        if face_identity is None:
            return jsonify({
                "status": "error",
                "success": False,
                "granted": False,
                "known": False,
                "message": "Face identity system is not available. Please check face_identity.py.",
            }), 503

        frame = None
        now = time.time()

        # -----------------------------------------------------------------
        # 1. Prefer the latest login/identity_loop frame — only if fresh.
        # -----------------------------------------------------------------
        latest_login_frame_path = app.config.get("LATEST_LOGIN_FRAME_PATH")
        latest_login_frame_time = float(app.config.get("LATEST_LOGIN_FRAME_TIME") or 0)

        if (
            latest_login_frame_path
            and os.path.exists(latest_login_frame_path)
            and (now - latest_login_frame_time) <= LATEST_FRAME_MAX_AGE_SECONDS
        ):
            frame = cv2.imread(latest_login_frame_path)

        # -----------------------------------------------------------------
        # 2. Fallback to latest general frame — only if fresh.
        # -----------------------------------------------------------------
        if frame is None:
            latest_frame_path = app.config.get("LATEST_FRAME_PATH")
            latest_frame_time = float(app.config.get("LATEST_FRAME_TIME") or 0)

            if (
                latest_frame_path
                and os.path.exists(latest_frame_path)
                and (now - latest_frame_time) <= LATEST_FRAME_MAX_AGE_SECONDS
            ):
                frame = cv2.imread(latest_frame_path)

        # -----------------------------------------------------------------
        # 3. Final fallback: in-memory vision frame — only if fresh.
        # -----------------------------------------------------------------
        if frame is None:
            frame_age = vision.get_frame_age()
            if frame_age is not None and frame_age <= LATEST_FRAME_MAX_AGE_SECONDS:
                frame = vision.get_current_frame()

        # -----------------------------------------------------------------
        # 4. Reject entirely if no fresh frame is available.
        # -----------------------------------------------------------------
        if frame is None:
            return jsonify({
                "status": "no_frame",
                "success": False,
                "granted": False,
                "known": False,
                "name": "Unknown",
                "message": "No fresh camera frame available. Please keep camera active.",
            }), 200

        # -----------------------------------------------------------------
        # 5. Run recognition under a lock (dlib is not fully thread-safe).
        # -----------------------------------------------------------------
        with recognition_lock:
            result = face_identity.recognize_from_frame(frame)

        # Apply safe filter and Identity Center metadata.
        if "_safe_face_result" in globals():
            result = _safe_face_result(result)

        result = _apply_identity_meta_to_face_result(result)

        known = bool(result.get("known", False))
        name = result.get("name", "Unknown") or "Unknown"
        access_level = result.get("access_level", "limited") or "limited"
        confidence = float(result.get("confidence", 0.0) or 0.0)
        face_count = int(result.get("face_count", 0) or 0)
        distance = result.get("distance")
        message = result.get("message", "Face recognition completed.")

        granted = bool(known)
        liveness_blocked = False

        # A single frame cannot prove the person is live (a photo would pass),
        # so this endpoint can no longer start a new session on its own.
        # It only refreshes a session that already belongs to the same person.
        # New face logins go through /login_face_live (blink check).
        if granted and FACE_LIVENESS_REQUIRED and session.get("current_user") != name:
            granted = False
            liveness_blocked = True

        if granted:
            _set_login_session(
                name=name,
                access_level=access_level,
                method=session.get("login_method") or "face",
                remember=bool(session.get("remember", False)),
            )

            final_message = f"Access granted. Welcome {name}."
        elif liveness_blocked:
            final_message = "Face recognized. Please sign in on the login page and blink to confirm."
        elif face_count == 0:
            final_message = "No face was detected clearly. Please look directly at the camera and try again."
        else:
            final_message = message or "Face was not recognized. Access remains blocked."

        access = {
            "success": True,
            "known": known,
            "granted": granted,
            "current_user": name if granted else "Unknown",
            "name": name if granted else "Unknown",
            "access_level": access_level if granted else "limited",
            "login_method": "face" if granted else "none",
            "privacy_mode": False if granted else True,
            "full_control": bool(granted and access_level == "full_control"),
            "message": final_message,
        }

        try:
            if granted:
                _update_identity_from_result(result)
        except Exception as sync_exc:
            print(f"[login_recognize identity sync warning] {sync_exc}")

        return jsonify({
            "status": "success" if granted else "denied",
            "success": True,
            "granted": granted,
            "known": known,
            "name": name if granted else "Unknown",
            "current_user": name if granted else "Unknown",
            "access_level": access_level if granted else "limited",
            "login_method": "face" if granted else "none",
            "privacy_mode": False if granted else True,
            "face_count": face_count,
            "confidence": confidence,
            "distance": distance,
            "message": final_message,
            "raw_result": result,
            "access": access,
            "timestamp": time.strftime("%H:%M:%S"),
        })

    except Exception as exc:
        print(f"[/login_recognize error] {exc}")
        traceback.print_exc()

        return jsonify({
            "status": "error",
            "success": False,
            "granted": False,
            "known": False,
            "message": f"Login recognition failed: {exc}",
        }), 500

@app.route("/login_face_live", methods=["POST"])
def login_face_live():
    """
    Face login with blink liveness.

    The login page sends a burst of frames (multipart field "frames").
    1. Liveness: the eyes must blink (open -> closed -> open) in the burst.
    2. Recognition runs on the frame where the eyes are most open.
    A session is created only when both pass.
    """
    def denied(status: str, message: str, extra: Optional[dict] = None, code: int = 200):
        payload = {
            "status": status,
            "success": False,
            "granted": False,
            "known": False,
            "name": "Unknown",
            "message": message,
            "timestamp": time.strftime("%H:%M:%S"),
        }
        if extra:
            payload.update(extra)
        return jsonify(payload), code

    try:
        if face_identity is None:
            return denied("error", "Face identity system is not available.", code=503)

        if liveness_checker is None or not liveness_checker.available:
            return denied("error", "Liveness engine is not available (liveness.py / face_recognition).", code=503)

        uploads = request.files.getlist("frames")[:LIVENESS_MAX_FRAMES]
        frames = []
        for file_storage in uploads:
            frame = _decode_uploaded_image(file_storage)
            if frame is not None:
                frames.append(frame)

        if len(frames) < 5:
            return denied("no_frame", "Not enough camera frames received. Please try again.")

        with recognition_lock:
            live = liveness_checker.check(frames)

        liveness_info = {k: v for k, v in live.items() if k != "message"}

        if not live.get("live"):
            return denied("liveness_failed", live.get("message", "Liveness check failed."),
                          {"liveness": liveness_info})

        best_frame = frames[live["best_frame_index"]]

        with recognition_lock:
            result = face_identity.recognize_from_frame(best_frame)

        result = _safe_face_result(result)
        result = _apply_identity_meta_to_face_result(result)

        if not bool(result.get("known", False)):
            return denied("denied", result.get("message") or "Face was not recognized. Access remains blocked.",
                          {"liveness": liveness_info, "face_count": int(result.get("face_count", 0) or 0)})

        name = result.get("name", "Unknown") or "Unknown"
        access_level = result.get("access_level", "limited") or "limited"

        _set_login_session(name=name, access_level=access_level, method="face_live", remember=False)

        try:
            _update_identity_from_result(result)
        except Exception as sync_exc:
            print(f"[login_face_live identity sync warning] {sync_exc}")

        return jsonify({
            "status": "success",
            "success": True,
            "granted": True,
            "known": True,
            "name": name,
            "current_user": name,
            "access_level": access_level,
            "login_method": "face_live",
            "privacy_mode": False,
            "full_control": access_level == "full_control",
            "confidence": float(result.get("confidence", 0.0) or 0.0),
            "liveness": liveness_info,
            "message": f"Liveness confirmed. Welcome {name}.",
            "timestamp": time.strftime("%H:%M:%S"),
        })

    except Exception as exc:
        print(f"[/login_face_live error] {exc}")
        traceback.print_exc()
        return denied("error", f"Face login failed: {exc}", code=500)


# =========================================================
# Login Fallback Routes
# PIN Login / User ID Login / Demo Access / Logout
# =========================================================

@app.route("/login_pin", methods=["POST"])
def login_pin():
    try:
        data = request.get_json(silent=True) or {}

        pin = str(data.get("pin", "")).strip()
        remember = bool(data.get("remember", False))

        if not pin:
            return jsonify({
                "success": False,
                "message": "PIN is required.",
            }), 400

        if not LOGIN_PIN:
            return jsonify({
                "success": False,
                "message": "PIN login is disabled. Set SARAS_LOGIN_PIN in .env.",
            }), 403

        if not hmac.compare_digest(pin, LOGIN_PIN):
            return jsonify({
                "success": False,
                "message": "Invalid PIN.",
            }), 401

        name = "PIN Admin"
        access_level = "admin"

        _set_login_session(
            name=name,
            access_level=access_level,
            method="pin",
            remember=remember,
        )

        return jsonify({
            "status": "success",
            "success": True,
            "known": True,
            "granted": True,
            "name": name,
            "current_user": name,
            "access_level": access_level,
            "login_method": "pin",
            "privacy_mode": False,
            "message": f"PIN login successful. Welcome {name}.",
        })

    except Exception as exc:
        print("[/login_pin error]")
        traceback.print_exc()

        return jsonify({
            "status": "error",
            "success": False,
            "message": "PIN login failed.",
            "error": str(exc),
        }), 500


@app.route("/login_user_id", methods=["POST"])
def login_user_id():
    try:
        data = request.get_json(silent=True) or {}

        user_id = str(data.get("user_id", "")).strip().lower()
        password = str(data.get("password", "")).strip()
        remember = bool(data.get("remember", False))

        if not user_id or not password:
            return jsonify({
                "success": False,
                "message": "User ID and password are required.",
            }), 400

        meta = _load_identity_meta()

        matched_name = None
        matched_user = None

        for name, user_data in meta.items():
            saved_user_id = str(user_data.get("user_id", "")).strip().lower()
            saved_password = str(user_data.get("password", "")).strip()

            if saved_user_id != user_id:
                continue

            matches, needs_upgrade = _password_matches(saved_password, password)
            if matches:
                if needs_upgrade:
                    user_data["password"] = _hash_password(password)
                    meta[name] = user_data
                    try:
                        _save_identity_meta(meta)
                    except Exception:
                        traceback.print_exc()
                matched_name = name
                matched_user = user_data
                break

        if matched_user is None:
            return jsonify({
                "success": False,
                "message": "Invalid User ID or password.",
            }), 401

        access_level = matched_user.get("access_level", "user")

        _set_login_session(
            name=matched_name,
            access_level=access_level,
            method="user_id",
            remember=remember,
        )

        return jsonify({
            "status": "success",
            "success": True,
            "known": True,
            "granted": True,
            "name": matched_name,
            "current_user": matched_name,
            "user_id": user_id,
            "access_level": access_level,
            "login_method": "user_id",
            "privacy_mode": False,
            "message": f"User ID login successful. Welcome {matched_name}.",
        })

    except Exception as exc:
        print("[/login_user_id error]")
        traceback.print_exc()

        return jsonify({
            "status": "error",
            "success": False,
            "message": "User ID login failed.",
            "error": str(exc),
        }), 500


@app.route("/login_demo", methods=["POST"])
def login_demo():
    try:
        data = request.get_json(silent=True) or {}
        remember = bool(data.get("remember", False))

        name = "Demo User"
        access_level = "guest"

        _set_login_session(
            name=name,
            access_level=access_level,
            method="demo",
            remember=remember,
        )

        return jsonify({
            "status": "success",
            "success": True,
            "known": True,
            "granted": True,
            "name": name,
            "current_user": name,
            "access_level": access_level,
            "login_method": "demo",
            "privacy_mode": False,
            "message": "Demo access enabled.",
        })

    except Exception as exc:
        print("[/login_demo error]")
        traceback.print_exc()

        return jsonify({
            "status": "error",
            "success": False,
            "message": "Demo access failed.",
            "error": str(exc),
        }), 500


@app.route("/logout", methods=["GET", "POST"])
def logout():
    """
    Logout current user and return SARAS to privacy mode.
    This route resets Flask session, the local identity_state, and the identity_system state when possible.
    """
    try:
        _clear_login_session()
        session.clear()

        logout_payload = {
            "known": False,
            "name": "Unknown",
            "current_user": "Unknown",
            "access_level": "limited",
            "privacy_mode": True,
            "full_control": False,
            "face_count": 0,
            "confidence": 0.0,
            "distance": None,
            "message": "Logged out. Privacy mode active.",
        }

        try:
            identity_state["auto_enabled"] = True
            identity_state["last_check_epoch"] = time.time()
            identity_state["last_check_time"] = time.strftime("%H:%M:%S")
            identity_state["known"] = False
            identity_state["current_user"] = "Unknown"
            identity_state["access_level"] = "limited"
            identity_state["privacy_mode"] = True
            identity_state["face_count"] = 0
            identity_state["confidence"] = 0.0
            identity_state["distance"] = None
            identity_state["message"] = "Logged out. Privacy mode active."
        except Exception as state_exc:
            print(f"[/logout identity_state sync warning] {state_exc}")

        try:
            if hasattr(identity_system, "logout"):
                identity_system.logout()
            elif hasattr(identity_system, "reset"):
                identity_system.reset()
            elif hasattr(identity_system, "set_auto_identity"):
                identity_system.set_auto_identity(True)
        except Exception as system_exc:
            print(f"[/logout identity_system sync warning] {system_exc}")

        try:
            _update_identity_from_result(logout_payload)
        except Exception as helper_exc:
            print(f"[/logout identity helper sync warning] {helper_exc}")

        return jsonify({
            "status": "success",
            "success": True,
            "known": False,
            "granted": False,
            "authorized": False,
            "recognized": False,
            "name": "Unknown",
            "current_user": "Unknown",
            "access_level": "limited",
            "login_method": "none",
            "privacy_mode": True,
            "full_control": False,
            "face_count": 0,
            "confidence": 0.0,
            "distance": None,
            "message": "Logged out. Privacy mode active.",
            "identity": logout_payload,
            "access": logout_payload,
            "timestamp": time.strftime("%H:%M:%S"),
        })

    except Exception as exc:
        print("[/logout error]")
        traceback.print_exc()

        return jsonify({
            "status": "error",
            "success": False,
            "known": False,
            "granted": False,
            "message": "Logout failed.",
            "error": str(exc),
        }), 500


@app.route("/live_boxes", methods=["GET"])
def live_boxes():
    try:
        result = vision.get_live_boxes(focus_target=_get_focus_target())
        result.update(_shared_status_payload())
        return jsonify(result)

    except Exception:
        print("[/live_boxes error]")
        traceback.print_exc()

        payload = {
            "status": "error",
            "message": "Failed to get live boxes.",
            "detections": [],
        }
        payload.update(_shared_status_payload())
        return jsonify(payload), 500


@app.route("/analyze_view", methods=["GET"])
def analyze_view():
    try:
        analysis = _fresh_analysis()
        reply = _build_reply_from_analysis(analysis)
        _update_scene_memory(analysis, user_command="Analyze View", response_text=reply)

        payload = {
            "status": "success" if analysis.get("status") != "error" else "error",
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/analyze_view error]")
        traceback.print_exc()
        fallback = vision.get_last_analysis()

        payload = {
            "status": "error",
            "reply": "An error occurred while analyzing the current view.",
            "analysis_result": fallback,
            "scene_memory": scene_memory,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload), 500


@app.route("/describe_scene", methods=["GET"])
def describe_scene():
    try:
        analysis = _fresh_analysis()
        reply = analysis.get("summary", "I could not describe the current scene.")
        _update_scene_memory(analysis, user_command="Describe Scene", response_text=reply)

        payload = {
            "status": "success" if analysis.get("status") != "error" else "error",
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/describe_scene error]")
        traceback.print_exc()
        fallback = vision.get_last_analysis()

        payload = {
            "status": "error",
            "reply": "An error occurred while describing the scene.",
            "analysis_result": fallback,
            "scene_memory": scene_memory,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload), 500


@app.route("/read_text", methods=["GET"])
def read_text():
    try:
        frame = vision.get_current_frame()

        if frame is None:
            payload = {
                "status": "error",
                "reply": "No frame available.",
            }
            payload.update(_shared_status_payload())
            return jsonify(payload)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        text_result = ""

        try:
            import pytesseract
            text_result = pytesseract.image_to_string(gray).strip()
        except Exception:
            text_result = ""

        if not text_result:
            payload = {
                "status": "success",
                "reply": "No readable text found.",
            }
            payload.update(_shared_status_payload())
            return jsonify(payload)

        cleaned = " ".join(text_result.split())

        payload = {
            "status": "success",
            "reply": cleaned,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/read_text error]")
        traceback.print_exc()

        payload = {
            "status": "error",
            "reply": "Failed to read text.",
        }
        payload.update(_shared_status_payload())
        return jsonify(payload), 500


@app.route("/take_snapshot", methods=["GET"])
def take_snapshot():
    try:
        frame = vision.get_current_frame()

        if frame is None:
            return jsonify({"status": "error", "message": "No frame available."}), 400

        filename = f"saras_snapshot_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000)}.jpg"
        output_path = os.path.join(SNAPSHOT_DIR, filename)

        saved = cv2.imwrite(output_path, frame)

        if not saved:
            return jsonify({"status": "error", "message": "Failed to save snapshot."}), 500

        payload = {
            "status": "success",
            "filename": filename,
            "type": "snapshot",
            "url": f"/static/snapshots/{filename}?t={int(time.time() * 1000)}",
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/take_snapshot error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to save snapshot."}), 500


@app.route("/delete_snapshot", methods=["POST"])
def delete_snapshot():
    try:
        denied_response = _require_full_control_json("delete snapshot")

        if denied_response is not None:
            return denied_response

        data = request.get_json(silent=True) or {}
        name = secure_filename(data.get("name", ""))
        image_type = (data.get("type") or "").strip().lower()

        if not name:
            return jsonify({"status": "error", "message": "Missing image name."}), 400

        if image_type == "analysis":
            path = os.path.join(ANALYSIS_DIR, name)
        else:
            path = os.path.join(SNAPSHOT_DIR, name)

        if not os.path.exists(path):
            return jsonify({"status": "error", "message": "Image not found."}), 404

        os.remove(path)

        payload = {
            "status": "success",
            "message": "Image deleted successfully.",
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/delete_snapshot error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to delete image."}), 500


@app.route("/recent_images", methods=["GET"])
def recent_images():
    try:
        snapshot_files = _safe_list_images(SNAPSHOT_DIR)
        analysis_files = _safe_list_images(ANALYSIS_DIR)

        combined = []

        for name in snapshot_files:
            full_path = os.path.join(SNAPSHOT_DIR, name)
            combined.append({
                "name": name,
                "type": "snapshot",
                "url": f"{_snapshot_url(name)}?t={int(os.path.getmtime(full_path) * 1000)}",
                "mtime": os.path.getmtime(full_path),
            })

        for name in analysis_files:
            full_path = os.path.join(ANALYSIS_DIR, name)
            combined.append({
                "name": name,
                "type": "analysis",
                "url": f"{_analysis_url(name)}?t={int(os.path.getmtime(full_path) * 1000)}",
                "mtime": os.path.getmtime(full_path),
            })

        combined.sort(key=lambda item: item["mtime"], reverse=True)
        combined = combined[:12]

        for item in combined:
            item.pop("mtime", None)

        payload = {
            "status": "success",
            "images": combined,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/recent_images error]")
        traceback.print_exc()
        return jsonify({"status": "error", "images": []}), 500


@app.route("/last_analysis", methods=["GET"])
def last_analysis():
    try:
        analysis = vision.get_last_analysis()

        payload = {
            "status": "success",
            "analysis_result": analysis,
            "scene_memory": scene_memory,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/last_analysis error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to load last analysis."}), 500


@app.route("/scene_memory", methods=["GET"])
def get_scene_memory():
    payload = {
        "status": "success",
        "scene_memory": scene_memory,
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/focus_status", methods=["GET"])
def focus_status():
    payload = {
        "status": "success",
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/tracking_status", methods=["GET"])
def tracking_status():
    payload = {
        "status": "success",
        "reply": _tracking_reply(),
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/scene_change_status", methods=["GET"])
def scene_change_status():
    try:
        analysis = _fresh_analysis()
        _update_scene_memory(
            analysis,
            user_command="Scene Change Status",
            response_text="Scene change status updated.",
        )
    except Exception:
        pass

    payload = {
        "status": "success",
        "reply": _scene_change_reply("scene change status"),
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/safety_status", methods=["GET"])
def safety_status():
    try:
        analysis = _fresh_analysis()
        _update_scene_memory(
            analysis,
            user_command="Safety Status",
            response_text="Safety and confidence status updated.",
        )
    except Exception:
        pass

    payload = {
        "status": "success",
        "reply": _safety_reply(),
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/face_status", methods=["GET"])
def face_status():
    payload = {
        "status": "success",
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/identity_status", methods=["GET"])
def identity_status():
    session_payload = _session_access_payload()

    if session_payload is not None:
        payload = {
            "status": "success",
            "reply": session_payload["message"],
            "identity": session_payload,
            "access": session_payload,
        }
        payload.update(_shared_status_payload())
        payload["identity"] = session_payload
        payload["access"] = session_payload
        return jsonify(payload)

    reply = _identity_reply()

    payload = {
        "status": "success",
        "reply": reply,
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/access_status", methods=["GET"])
def access_status():
    session_payload = _session_access_payload()

    if session_payload is not None:
        payload = {
            "status": "success",
            "reply": session_payload["message"],
            "access": session_payload,
            "identity": session_payload,
        }
        payload.update(_shared_status_payload())
        payload["access"] = session_payload
        payload["identity"] = session_payload
        return jsonify(payload)

    reply = _access_reply()

    payload = {
        "status": "success",
        "reply": reply,
        "access": _access_payload(),
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/brain_status", methods=["GET"])
def brain_status():
    payload = {
        "status": "success",
        "scene_memory": scene_memory,
    }
    payload.update(_shared_status_payload())
    return jsonify(payload)


@app.route("/ask_brain", methods=["POST"])
def ask_brain():
    try:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()

        if not message:
            return jsonify({"status": "error", "message": "Empty message."}), 400

        intent, requested_object = _classify_request(message)

        if intent == "memory_query":
            reply = _handle_memory_query(message)
            scene_memory["last_user_command"] = message
            scene_memory["last_response"] = reply

            payload = {
                "status": "success",
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "intent": intent,
            }
            payload.update(_shared_status_payload())
            return jsonify(payload)

        analysis = _fresh_analysis()

        if _is_general_knowledge_question(message):
            reply = _ask_general_ai(message, analysis)
        else:
            fallback = _general_text_reply(message, analysis)
            reply = _brain_process_query(message, fallback)

        _update_scene_memory(analysis, user_command=message, response_text=reply)

        payload = {
            "status": "success",
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
            "intent": intent,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/ask_brain error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to ask brain."}), 500


@app.route("/send_text", methods=["POST"])
def send_text():
    try:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()

        if not message:
            return jsonify({"status": "error", "message": "Empty message."}), 400

        intent, requested_object = _classify_request(message)

        if intent == "focus_command":
            reply = _handle_focus_command(message)
            scene_memory["last_user_command"] = message
            scene_memory["last_response"] = reply

            payload = {
                "status": "success",
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "intent": intent,
            }
            payload.update(_shared_status_payload())
            return jsonify(payload)

        if intent == "memory_query":
            reply = _handle_memory_query(message)
            scene_memory["last_user_command"] = message
            scene_memory["last_response"] = reply

            payload = {
                "status": "success",
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "intent": intent,
            }
            payload.update(_shared_status_payload())
            return jsonify(payload)

        analysis = _fresh_analysis()

        if intent == "scene_query":
            reply = _handle_scene_query(message, analysis)

        elif intent == "object_query" and requested_object:
            reply = _handle_object_query(message, analysis, requested_object)

        else:
            reply = _handle_general_query(message, analysis)

        _update_scene_memory(analysis, user_command=message, response_text=reply)

        payload = {
            "status": "success",
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
            "intent": intent,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/send_text error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to process text message."}), 500


@app.route("/process_voice_upload", methods=["POST"])
def process_voice_upload():
    try:
        if "audio" not in request.files:
            return jsonify({"status": "error", "message": "No audio file provided."}), 400

        audio_file = request.files["audio"]

        if audio_file.filename == "":
            return jsonify({"status": "error", "message": "Empty audio file."}), 400

        filename = secure_filename(audio_file.filename or "voice.webm")
        temp_audio_path = os.path.join(TEMP_DIR, filename)
        audio_file.save(temp_audio_path)

        transcript = ""

        if speech_engine is not None:
            try:
                transcript = (speech_engine.process_audio_file(temp_audio_path) or "").strip()
            except Exception as exc:
                print(f"[speech process error] {exc}")
                transcript = ""

        if not transcript:
            transcript = "Describe the current scene."

        intent, requested_object = _classify_request(transcript)

        if intent == "focus_command":
            reply = _handle_focus_command(transcript)
            scene_memory["last_user_command"] = transcript
            scene_memory["last_response"] = reply

            payload = {
                "status": "success",
                "user": transcript,
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "intent": intent,
            }
            payload.update(_shared_status_payload())
            return jsonify(payload)

        if intent == "memory_query":
            reply = _handle_memory_query(transcript)
            scene_memory["last_user_command"] = transcript
            scene_memory["last_response"] = reply

            payload = {
                "status": "success",
                "user": transcript,
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "intent": intent,
            }
            payload.update(_shared_status_payload())
            return jsonify(payload)

        analysis = _fresh_analysis()
        lower_msg = transcript.lower().strip()

        if "read" in lower_msg and "text" in lower_msg:
            frame = vision.get_current_frame()

            if frame is None:
                reply = "No frame available."
            else:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (3, 3), 0)

                text_result = ""

                try:
                    import pytesseract
                    text_result = pytesseract.image_to_string(gray).strip()
                except Exception:
                    text_result = ""

                reply = " ".join(text_result.split()) if text_result else "No readable text found."

        elif intent == "scene_query":
            reply = _handle_scene_query(transcript, analysis)

        elif intent == "object_query" and requested_object:
            reply = _handle_object_query(transcript, analysis, requested_object)

        else:
            reply = _handle_general_query(transcript, analysis)

        _update_scene_memory(analysis, user_command=transcript, response_text=reply)

        try:
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
        except Exception:
            pass

        payload = {
            "status": "success",
            "user": transcript,
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
            "intent": intent,
        }
        payload.update(_shared_status_payload())
        return jsonify(payload)

    except Exception:
        print("[/process_voice_upload error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to process voice upload."}), 500



# ============================================================
# SARAS AI HUB - API Compatibility Routes Fix
# Author: Abdulrahman Shaalan
#
# Purpose:
# Fix missing POST routes used by static/js/app.js without replacing
# the original SARAS backend logic.
# ============================================================


def _saras_frontend_payload(reply, status="success", extra=None):
    """
    Standard JSON payload expected by static/js/app.js.
    """
    payload = {
        "status": status,
        "ok": status == "success",
        "reply": reply,
    }

    if extra and isinstance(extra, dict):
        payload.update(extra)

    try:
        payload.update(_shared_status_payload())
    except Exception:
        pass

    return payload


@app.route("/api/chat", methods=["POST"])
@app.route("/chat", methods=["POST"])
@app.route("/ask", methods=["POST"])
@app.route("/process_text", methods=["POST"])
def api_chat_compatibility():
    """
    Compatibility route for static/js/app.js chat calls.
    Uses the existing SARAS decision layer and memory system.
    """
    try:
        data = request.get_json(silent=True) or {}

        message = (
            data.get("message")
            or data.get("text")
            or data.get("question")
            or data.get("prompt")
            or ""
        ).strip()

        if not message:
            return jsonify(
                _saras_frontend_payload(
                    "Please type a message so I can answer you.",
                    status="error",
                )
            ), 400

        intent, requested_object = _classify_request(message)

        if intent == "focus_command":
            reply = _handle_focus_command(message)
            scene_memory["last_user_command"] = message
            scene_memory["last_response"] = reply

            return jsonify(
                _saras_frontend_payload(
                    reply,
                    extra={
                        "intent": intent,
                        "scene_memory": scene_memory,
                        "analysis_result": vision.get_last_analysis(),
                    },
                )
            )

        if intent == "memory_query":
            reply = _handle_memory_query(message)
            scene_memory["last_user_command"] = message
            scene_memory["last_response"] = reply

            return jsonify(
                _saras_frontend_payload(
                    reply,
                    extra={
                        "intent": intent,
                        "scene_memory": scene_memory,
                        "analysis_result": vision.get_last_analysis(),
                    },
                )
            )

        analysis = _fresh_analysis()

        if intent == "scene_query":
            reply = _handle_scene_query(message, analysis)
        elif intent == "object_query" and requested_object:
            reply = _handle_object_query(message, analysis, requested_object)
        else:
            reply = _handle_general_query(message, analysis)

        _update_scene_memory(
            analysis,
            user_command=message,
            response_text=reply,
        )

        return jsonify(
            _saras_frontend_payload(
                reply,
                extra={
                    "intent": intent,
                    "scene_memory": scene_memory,
                    "analysis_result": analysis,
                },
            )
        )

    except Exception:
        print("[api_chat_compatibility error]")
        traceback.print_exc()

        return jsonify(
            _saras_frontend_payload(
                "Failed to process chat message.",
                status="error",
            )
        ), 500


@app.route("/api/analyze", methods=["POST"])
@app.route("/analyze", methods=["POST"])
@app.route("/analyze_scene", methods=["POST"])
@app.route("/visual_analysis", methods=["POST"])
def api_analyze_compatibility():
    """
    Compatibility route for Analyze button.
    Uses the original SARAS vision logic.
    """
    try:
        analysis = _fresh_analysis()
        reply = _build_reply_from_analysis(analysis)

        _update_scene_memory(
            analysis,
            user_command="Analyze Scene",
            response_text=reply,
        )

        return jsonify(
            _saras_frontend_payload(
                reply,
                extra={
                    "analysis_result": analysis,
                    "scene_memory": scene_memory,
                },
            )
        )

    except Exception:
        print("[api_analyze_compatibility error]")
        traceback.print_exc()

        try:
            fallback = vision.get_last_analysis()
        except Exception:
            fallback = {}

        return jsonify(
            _saras_frontend_payload(
                "An error occurred while analyzing the current view.",
                status="error",
                extra={
                    "analysis_result": fallback,
                    "scene_memory": scene_memory,
                },
            )
        ), 500


@app.route("/api/describe", methods=["POST"])
@app.route("/describe", methods=["POST"])
@app.route("/describe_scene", methods=["POST"])
def api_describe_compatibility():
    """
    Compatibility route for Describe button.
    """
    try:
        analysis = _fresh_analysis()
        reply = analysis.get("summary", "I could not describe the current scene.")

        _update_scene_memory(
            analysis,
            user_command="Describe Scene",
            response_text=reply,
        )

        return jsonify(
            _saras_frontend_payload(
                reply,
                extra={
                    "analysis_result": analysis,
                    "scene_memory": scene_memory,
                },
            )
        )

    except Exception:
        print("[api_describe_compatibility error]")
        traceback.print_exc()

        return jsonify(
            _saras_frontend_payload(
                "An error occurred while describing the scene.",
                status="error",
            )
        ), 500


@app.route("/api/read_text", methods=["POST"])
@app.route("/read_text", methods=["POST"])
@app.route("/api/ocr", methods=["POST"])
@app.route("/ocr", methods=["POST"])
def api_read_text_compatibility():
    """
    Compatibility route for Read Text button.
    The original /read_text route may use GET while app.js sends POST.
    """
    try:
        frame = vision.get_current_frame()

        if frame is None:
            return jsonify(
                _saras_frontend_payload(
                    "No frame available for reading text.",
                    status="error",
                )
            ), 400

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        try:
            import pytesseract
            text_result = pytesseract.image_to_string(gray).strip()
        except Exception:
            text_result = ""

        if not text_result:
            reply = "No readable text found."
        else:
            reply = " ".join(text_result.split())

        scene_memory["last_user_command"] = "Read Text"
        scene_memory["last_response"] = reply

        return jsonify(
            _saras_frontend_payload(
                reply,
                extra={
                    "ocr_text": reply,
                    "scene_memory": scene_memory,
                },
            )
        )

    except Exception:
        print("[api_read_text_compatibility error]")
        traceback.print_exc()

        return jsonify(
            _saras_frontend_payload(
                "Failed to read text from the camera frame.",
                status="error",
            )
        ), 500


@app.route("/api/snapshot", methods=["POST"])
@app.route("/snapshot", methods=["POST"])
@app.route("/capture", methods=["POST"])
def api_snapshot_compatibility():
    """
    Compatibility route for Snapshot button.
    The original /take_snapshot route may use GET while app.js sends POST.
    """
    try:
        frame = vision.get_current_frame()

        if frame is None:
            return jsonify(
                _saras_frontend_payload(
                    "No frame available for snapshot.",
                    status="error",
                )
            ), 400

        filename = (
            f"saras_snapshot_"
            f"{time.strftime('%Y%m%d_%H%M%S')}_"
            f"{int(time.time() * 1000)}.jpg"
        )

        output_path = os.path.join(SNAPSHOT_DIR, filename)
        saved = cv2.imwrite(output_path, frame)

        if not saved:
            return jsonify(
                _saras_frontend_payload(
                    "Failed to save snapshot.",
                    status="error",
                )
            ), 500

        snapshot_url = _snapshot_url(filename)
        reply = "Snapshot captured successfully."

        scene_memory["last_user_command"] = "Snapshot"
        scene_memory["last_response"] = reply

        return jsonify(
            _saras_frontend_payload(
                reply,
                extra={
                    "snapshot": snapshot_url,
                    "snapshot_url": snapshot_url,
                    "filename": filename,
                    "scene_memory": scene_memory,
                },
            )
        )

    except Exception:
        print("[api_snapshot_compatibility error]")
        traceback.print_exc()

        return jsonify(
            _saras_frontend_payload(
                "Failed to capture snapshot.",
                status="error",
            )
        ), 500


# =========================================================
# SARAS v2 — System Health Monitor
# =========================================================

@app.route("/api/system_health", methods=["GET", "POST"])
def api_system_health():
    """
    Lightweight status endpoint — only reads existing in-memory state.
    Never calls heavy vision or face recognition code.
    Never exposes API keys.
    """
    try:
        now = time.time()

        # --- Uptime ---
        uptime_seconds = round(now - APP_START_TIME, 1)

        # --- AI provider info (read from general_ai if available) ---
        ai_provider = os.getenv("SARAS_AI_PROVIDER", "ollama")
        ai_key_configured = bool(os.getenv("OPENROUTER_API_KEY", "").strip())

        if general_ai is not None:
            try:
                ai_status = general_ai.status()
                ai_provider = ai_status.get("provider", ai_provider)
                # Check key via status dict if available, without re-reading env.
                if "api_key_set" in ai_status:
                    ai_key_configured = bool(ai_status["api_key_set"])
            except Exception:
                pass

        # --- Frame freshness ---
        frame_age = vision.get_frame_age()          # None if never received
        latest_frame_age = round(frame_age, 2) if frame_age is not None else None

        if frame_age is not None and frame_age <= LATEST_FRAME_MAX_AGE_SECONDS:
            camera_status = "active"
        else:
            camera_status = "waiting"

        # --- Identity state (read global dict — no recognition call) ---
        id_state = dict(identity_state)             # shallow copy — safe
        identity_known = bool(id_state.get("known", False))
        identity_user = id_state.get("current_user", "Unknown") or "Unknown"
        access_level = id_state.get("access_level", "limited") or "limited"

        if identity_known:
            identity_status = f"Authorized: {identity_user}"
        elif camera_status == "active":
            identity_status = "Checking"
        else:
            identity_status = "Waiting"

        # --- Readiness score (simple heuristic, 0-100) ---
        score = 60                                  # base: server running
        if camera_status == "active":
            score += 20
        if identity_known:
            score += 10
        if ai_key_configured:
            score += 5
        if face_identity is not None:
            score += 5
        readiness_score = min(score, 100)

        return jsonify({
            "success": True,
            "version": "SARAS v2",
            "server_time": time.strftime("%H:%M:%S"),
            "uptime_seconds": uptime_seconds,
            "ai_provider": ai_provider,
            "ai_key_configured": ai_key_configured,
            "latest_frame_age": latest_frame_age,
            "camera_status": camera_status,
            "identity_status": identity_status,
            "identity_user": identity_user,
            "identity_known": identity_known,
            "access_level": access_level,
            "live_backend": True,
            "readiness_score": readiness_score,
            "last_error": "None",
        })

    except Exception as exc:
        traceback.print_exc()
        return jsonify({
            "success": False,
            "version": "SARAS v2",
            "server_time": time.strftime("%H:%M:%S"),
            "live_backend": True,
            "last_error": str(exc),
        }), 500