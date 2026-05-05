import base64
import os
import time
import traceback
from typing import Optional, Tuple

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from vision import SarasVision

try:
    from speech import SarasSpeech
except Exception:
    SarasSpeech = None


app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
ANALYSIS_DIR = os.path.join(STATIC_DIR, "analysis")
SNAPSHOT_DIR = os.path.join(STATIC_DIR, "snapshots")
TEMP_DIR = os.path.join(STATIC_DIR, "temp")

for folder in [STATIC_DIR, ANALYSIS_DIR, SNAPSHOT_DIR, TEMP_DIR]:
    os.makedirs(folder, exist_ok=True)

vision = SarasVision(
    model_path="yolov8n.pt",
    analysis_dir=ANALYSIS_DIR,
    min_confidence=0.35,
    live_confidence=0.38,
    min_box_area=1600,
    smoothing_alpha=0.60,
    detection_cache_ttl=1.0,
    max_history=12,
)

speech_engine = SarasSpeech() if SarasSpeech is not None else None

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


# =========================================================
# Helpers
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

    files.sort(key=lambda x: x[1], reverse=True)
    return [name for name, _ in files]


def _snapshot_url(filename: str) -> str:
    return f"/static/snapshots/{filename}"


def _analysis_url(filename: str) -> str:
    return f"/static/analysis/{filename}"


def _normalize_label(label: str) -> str:
    return label.lower().strip().replace("_", " ")


def _human_name(label: str) -> str:
    if _normalize_label(label) == "cell phone":
        return "phone"
    return label


def _human_list(items):
    if not items:
        return "nothing"
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


# =========================================================
# Focus helpers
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


def _get_focus_target() -> Optional[str]:
    return focus_state.get("target")


def _get_focus_payload() -> dict:
    target = _get_focus_target()
    return {
        "target": _human_name(target) if target else "None",
        "updated_at": focus_state.get("updated_at"),
    }


# =========================================================
# Scene / memory helpers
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
    return [d for d in detections if _normalize_label(d.get("label", "")) == _normalize_label(label)]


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
        found = [d for d in detections if _normalize_label(d.get("label", "")) == _normalize_label(label)]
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


def _update_scene_memory(analysis: dict, user_command: Optional[str] = None, response_text: Optional[str] = None):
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


def _memory_reply(message: str) -> Optional[str]:
    text = message.lower().strip()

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

    if "what changed" in text or "did anything change" in text:
        prev_objects = scene_memory.get("previous_detected_objects", [])
        curr_objects = scene_memory.get("last_detected_objects", [])

        if not prev_objects:
            return "I do not have enough memory yet to compare scene changes."

        prev_set = set(prev_objects)
        curr_set = set(curr_objects)

        appeared = sorted(curr_set - prev_set)
        disappeared = sorted(prev_set - curr_set)

        if not appeared and not disappeared:
            return "I do not detect a major object-level change between the last two remembered scenes."

        parts = []
        if appeared:
            parts.append(f"new objects appeared: {_human_list(appeared)}")
        if disappeared:
            parts.append(f"objects disappeared: {_human_list(disappeared)}")

        return "I noticed that " + " and ".join(parts) + "."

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

    if "what do you remember" in text or "memory status" in text:
        return (
            f"I remember the last scene as: {scene_memory.get('last_scene_summary', 'None')} "
            f"The last main object was {scene_memory.get('last_primary_object', 'None')}. "
            f"The last command was {scene_memory.get('last_user_command', 'None')}."
        )

    return None


# =========================================================
# Focus commands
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

    if text in {"clear focus", "remove focus", "stop focus"}:
        _set_focus_target(None)
        return "Focus mode has been cleared."

    if text in {"what is the focus", "what is current focus", "current focus"}:
        target = _get_focus_target()
        if not target:
            return "There is no active focus target right now."
        return f"The current focus target is {_human_name(target)}."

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

    if any(phrase in text for phrase in [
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
    ]):
        return "scene_query", None

    requested_object = _extract_object_from_message(message)
    if requested_object and any(phrase in text for phrase in [
        "is there",
        "do you see",
        "where is",
        "how many",
        "count",
    ]):
        return "object_query", requested_object

    return "general_query", None


def _handle_focus_command(message: str) -> str:
    reply = _focus_direct_reply(message)
    return reply or "Focus command could not be processed."


def _handle_memory_query(message: str) -> str:
    reply = _memory_reply(message)
    return reply or "I do not have a memory answer for that yet."


def _handle_scene_query(message: str, analysis: dict) -> str:
    text = message.lower().strip()

    if "what do you see" in text or "describe the scene" in text or text == "describe scene" or text == "scene":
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
    return _general_text_reply(message, analysis)


# =========================================================
# General reply / analysis
# =========================================================

def _general_text_reply(message: str, analysis: dict) -> str:
    lower_msg = message.lower().strip()
    scene_context = analysis.get("summary", "")

    if lower_msg in {"who are you", "what are you", "introduce yourself"}:
        return (
            "I am SARAS AI Hub, a vision-enabled assistant. "
            "I can analyze the live camera scene, describe what I see, "
            "detect objects, read visible text, save snapshots, remember recent scene context, "
            "answer scene-related questions, and focus on specific objects."
        )

    if lower_msg in {"hello", "hi", "hey", "hello saras", "hi saras"}:
        return "Hello, I am SARAS. I am ready to analyze the scene and help you."

    if lower_msg in {"what can you do", "help", "abilities", "features"}:
        return (
            "I can analyze the live camera, describe the scene, detect people and objects, "
            "read visible text, save snapshots, remember recent scene context, "
            "answer questions about what is visible, and focus on specific objects."
        )

    if lower_msg in {"how are you", "how are you?"}:
        return "I am ready and working well. The camera and analysis system are active."

    if scene_context:
        return (
            f"I do not have a dedicated answer for '{message}' yet. "
            f"Based on the current scene, {scene_context}"
        )

    return f"I received your message: {message}"


def _fresh_analysis() -> dict:
    return vision.analyze_current_frame(focus_target=_get_focus_target())


# =========================================================
# Routes
# =========================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/manifest.json")
def manifest():
    return send_from_directory(STATIC_DIR, "manifest.json")


@app.route("/sw.js")
def sw():
    return send_from_directory(STATIC_DIR, "sw.js")


@app.route("/upload_frame", methods=["POST"])
def upload_frame():
    try:
        data = request.get_json(silent=True) or {}
        image_data = data.get("image")

        if not image_data:
            return jsonify({"status": "error", "message": "No image provided."}), 400

        frame = _decode_base64_image(image_data)
        if frame is None:
            return jsonify({"status": "error", "message": "Invalid frame."}), 400

        vision.set_current_frame(frame)
        return jsonify({"status": "success"})
    except Exception as exc:
        print(f"[/upload_frame error] {exc}")
        return jsonify({"status": "error", "message": "Failed to upload frame."}), 500


@app.route("/live_boxes", methods=["GET"])
def live_boxes():
    try:
        result = vision.get_live_boxes(focus_target=_get_focus_target())
        result["focus"] = _get_focus_payload()
        return jsonify(result)
    except Exception:
        print("[/live_boxes error]")
        traceback.print_exc()
        return jsonify({
            "status": "error",
            "message": "Failed to get live boxes.",
            "detections": [],
            "focus": _get_focus_payload(),
        }), 500


@app.route("/analyze_view", methods=["GET"])
def analyze_view():
    try:
        analysis = _fresh_analysis()
        reply = _build_reply_from_analysis(analysis)
        _update_scene_memory(analysis, user_command="Analyze View", response_text=reply)

        return jsonify({
            "status": "success" if analysis.get("status") != "error" else "error",
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
            "focus": _get_focus_payload(),
        })
    except Exception:
        print("[/analyze_view error]")
        traceback.print_exc()
        fallback = vision.get_last_analysis()
        return jsonify({
            "status": "error",
            "reply": "An error occurred while analyzing the current view.",
            "analysis_result": fallback,
            "scene_memory": scene_memory,
            "focus": _get_focus_payload(),
        }), 500


@app.route("/describe_scene", methods=["GET"])
def describe_scene():
    try:
        analysis = _fresh_analysis()
        reply = analysis.get("summary", "I could not describe the current scene.")
        _update_scene_memory(analysis, user_command="Describe Scene", response_text=reply)

        return jsonify({
            "status": "success" if analysis.get("status") != "error" else "error",
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
            "focus": _get_focus_payload(),
        })
    except Exception:
        print("[/describe_scene error]")
        traceback.print_exc()
        fallback = vision.get_last_analysis()
        return jsonify({
            "status": "error",
            "reply": "An error occurred while describing the scene.",
            "analysis_result": fallback,
            "scene_memory": scene_memory,
            "focus": _get_focus_payload(),
        }), 500


@app.route("/read_text", methods=["GET"])
def read_text():
    try:
        frame = vision.get_current_frame()
        if frame is None:
            return jsonify({
                "status": "error",
                "reply": "No frame available.",
                "focus": _get_focus_payload(),
            })

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        text_result = ""
        try:
            import pytesseract
            text_result = pytesseract.image_to_string(gray).strip()
        except Exception:
            text_result = ""

        if not text_result:
            return jsonify({
                "status": "success",
                "reply": "No readable text found.",
                "focus": _get_focus_payload(),
            })

        cleaned = " ".join(text_result.split())
        return jsonify({
            "status": "success",
            "reply": cleaned,
            "focus": _get_focus_payload(),
        })
    except Exception:
        print("[/read_text error]")
        traceback.print_exc()
        return jsonify({
            "status": "error",
            "reply": "Failed to read text.",
            "focus": _get_focus_payload(),
        }), 500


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

        return jsonify({
            "status": "success",
            "filename": filename,
            "type": "snapshot",
            "url": f"/static/snapshots/{filename}?t={int(time.time() * 1000)}",
            "focus": _get_focus_payload(),
        })
    except Exception:
        print("[/take_snapshot error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to save snapshot."}), 500


@app.route("/delete_snapshot", methods=["POST"])
def delete_snapshot():
    try:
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
        return jsonify({"status": "success", "focus": _get_focus_payload()})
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

        return jsonify({
            "status": "success",
            "images": combined,
            "focus": _get_focus_payload(),
        })
    except Exception:
        print("[/recent_images error]")
        traceback.print_exc()
        return jsonify({"status": "error", "images": []}), 500


@app.route("/last_analysis", methods=["GET"])
def last_analysis():
    try:
        analysis = vision.get_last_analysis()
        return jsonify({
            "status": "success",
            "analysis_result": analysis,
            "scene_memory": scene_memory,
            "focus": _get_focus_payload(),
        })
    except Exception:
        print("[/last_analysis error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to load last analysis."}), 500


@app.route("/scene_memory", methods=["GET"])
def get_scene_memory():
    return jsonify({
        "status": "success",
        "scene_memory": scene_memory,
        "focus": _get_focus_payload(),
    })


@app.route("/focus_status", methods=["GET"])
def focus_status():
    return jsonify({
        "status": "success",
        "focus": _get_focus_payload(),
    })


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
            return jsonify({
                "status": "success",
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "focus": _get_focus_payload(),
                "intent": intent,
            })

        if intent == "memory_query":
            reply = _handle_memory_query(message)
            scene_memory["last_user_command"] = message
            scene_memory["last_response"] = reply
            return jsonify({
                "status": "success",
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "focus": _get_focus_payload(),
                "intent": intent,
            })

        analysis = _fresh_analysis()

        if intent == "scene_query":
            reply = _handle_scene_query(message, analysis)
        elif intent == "object_query" and requested_object:
            reply = _handle_object_query(message, analysis, requested_object)
        else:
            reply = _handle_general_query(message, analysis)

        _update_scene_memory(analysis, user_command=message, response_text=reply)

        return jsonify({
            "status": "success",
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
            "focus": _get_focus_payload(),
            "intent": intent,
        })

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
            return jsonify({
                "status": "success",
                "user": transcript,
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "focus": _get_focus_payload(),
                "intent": intent,
            })

        if intent == "memory_query":
            reply = _handle_memory_query(transcript)
            scene_memory["last_user_command"] = transcript
            scene_memory["last_response"] = reply
            return jsonify({
                "status": "success",
                "user": transcript,
                "reply": reply,
                "analysis_result": vision.get_last_analysis(),
                "scene_memory": scene_memory,
                "focus": _get_focus_payload(),
                "intent": intent,
            })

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

        return jsonify({
            "status": "success",
            "user": transcript,
            "reply": reply,
            "analysis_result": analysis,
            "scene_memory": scene_memory,
            "focus": _get_focus_payload(),
            "intent": intent,
        })

    except Exception:
        print("[/process_voice_upload error]")
        traceback.print_exc()
        return jsonify({"status": "error", "message": "Failed to process voice upload."}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)