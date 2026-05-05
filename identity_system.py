# identity_system.py
# Developed by Abdulrahman Shaalan

import threading
import time
from typing import Optional


class SarasIdentitySystem:
    """
    Local identity, privacy mode, and access-control system for SARAS.

    This class isolates face recognition from the main Flask application.
    It also protects face_recognition/dlib operations using a Lock.
    """

    def __init__(self, face_identity, vision):
        self.face_identity = face_identity
        self.vision = vision
        self.lock = threading.Lock()

        self.state = {
            "auto_enabled": True,
            "interval_seconds": 5,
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

        self.sensitive_commands = [
            "delete face",
            "delete snapshot",
            "clear memory",
            "reset memory",
            "system control",
            "admin mode",
        ]

    # =====================================================
    # Payloads
    # =====================================================

    def identity_payload(self) -> dict:
        return dict(self.state)

    def access_payload(self) -> dict:
        return {
            "known": self.state.get("known", False),
            "current_user": self.state.get("current_user", "Unknown"),
            "access_level": self.state.get("access_level", "limited"),
            "privacy_mode": self.state.get("privacy_mode", True),
            "full_control": self.has_full_control(),
            "message": self.state.get("message", "No identity status available."),
        }

    def face_status_payload(self) -> dict:
        if self.face_identity is None:
            return {
                "available": False,
                "message": "face_identity.py is not available.",
            }

        try:
            return self.face_identity.status()

        except Exception as exc:
            return {
                "available": False,
                "message": f"Face identity status error: {exc}",
            }

    # =====================================================
    # State Management
    # =====================================================

    def update_from_result(self, result: dict) -> None:
        self.state["last_check_epoch"] = time.time()
        self.state["last_check_time"] = time.strftime("%H:%M:%S")
        self.state["known"] = bool(result.get("known", False))
        self.state["current_user"] = result.get("name", "Unknown")
        self.state["access_level"] = result.get("access_level", "limited")
        self.state["privacy_mode"] = bool(result.get("privacy_mode", True))
        self.state["face_count"] = int(result.get("face_count", 0) or 0)
        self.state["confidence"] = float(result.get("confidence", 0.0) or 0.0)
        self.state["distance"] = result.get("distance")
        self.state["message"] = result.get("message", "Identity checked.")

    def set_unknown(self, message: str) -> None:
        now = time.time()

        self.state["last_check_epoch"] = now
        self.state["last_check_time"] = time.strftime("%H:%M:%S")
        self.state["known"] = False
        self.state["current_user"] = "Unknown"
        self.state["access_level"] = "limited"
        self.state["privacy_mode"] = True
        self.state["face_count"] = 0
        self.state["confidence"] = 0.0
        self.state["distance"] = None
        self.state["message"] = message

    # =====================================================
    # Identity Recognition
    # =====================================================

    def auto_tick(self, force: bool = False) -> dict:
        """
        Run identity recognition only when needed.

        Important:
        - Do not call this from /upload_frame.
        - Use force=True only for manual recognition or direct identity checks.
        """
        if self.face_identity is None:
            self.state["message"] = "Face identity system is not available."
            return self.identity_payload()

        if not self.state.get("auto_enabled", True) and not force:
            return self.identity_payload()

        now = time.time()
        last_check = float(self.state.get("last_check_epoch", 0.0) or 0.0)
        interval = float(self.state.get("interval_seconds", 5) or 5)

        if not force and (now - last_check) < interval:
            return self.identity_payload()

        frame = self.vision.get_current_frame()

        if frame is None:
            self.set_unknown("No camera frame is available for identity check.")
            return self.identity_payload()

        try:
            with self.lock:
                result = self.face_identity.recognize_from_frame(frame)

            self.update_from_result(result)

        except Exception as exc:
            self.set_unknown(f"Auto identity error: {exc}")

        return self.identity_payload()

    def recognize_current_frame(self) -> str:
        if self.face_identity is None:
            return "Face identity system is not available. Please check face_identity.py."

        frame = self.vision.get_current_frame()

        if frame is None:
            return "No camera frame is available. Please open the camera and try again."

        try:
            with self.lock:
                result = self.face_identity.recognize_from_frame(frame)

            self.update_from_result(result)
            return result.get("message", "Face recognition completed.")

        except Exception as exc:
            return f"Face recognition failed: {exc}"

    # =====================================================
    # Replies
    # =====================================================

    def identity_reply(self) -> str:
        self.auto_tick(force=True)

        if self.state.get("known"):
            user = self.state.get("current_user", "Unknown")
            confidence = self.state.get("confidence", 0.0)
            last_check = self.state.get("last_check_time", "unknown")

            return (
                f"Known user detected: {user}. "
                f"Access level: full control. "
                f"Privacy mode: off. "
                f"Confidence: {confidence:.2f}. "
                f"Last identity check: {last_check}."
            )

        message = self.state.get(
            "message",
            "Unknown person detected. Privacy mode active.",
        )

        if self.state.get("face_count", 0) > 0:
            return f"{message} Access level: limited."

        return "No known user is detected right now. Privacy mode is active."

    def access_reply(self) -> str:
        self.auto_tick(force=True)

        if self.has_full_control():
            user = self.state.get("current_user", "Unknown")
            return (
                f"Access granted. Known authorized user detected: {user}. "
                "Full control mode is active. Privacy mode is off."
            )

        current_user = self.state.get("current_user", "Unknown")
        return (
            f"Access limited. Current identity: {current_user}. "
            "Privacy mode is active. Sensitive commands are restricted."
        )

      # =====================================================
    # Access Control
    # =====================================================

    def normalized_access_level(self) -> str:
        level = str(
            self.state.get("access_level", "limited") or "limited"
        ).lower().strip()

        aliases = {
            "admin": "admin",
            "administrator": "admin",
            "full": "full_control",
            "full control": "full_control",
            "full_control": "full_control",
            "owner": "full_control",
            "developer": "full_control",
            "user": "user",
            "known": "user",
            "guest": "limited",
            "limited": "limited",
            "locked": "locked",
            "unknown": "locked",
        }

        return aliases.get(level, "limited")


    def public_identity_payload(self) -> dict:
        known = bool(self.state.get("known", False))
        access_level = self.normalized_access_level()
        access_level = self.normalized_access_level()

        if not known:
            access_level = "locked"

        privacy_mode = bool(self.state.get("privacy_mode", True))

        if known and access_level in {"admin", "full_control"}:
            privacy_mode = False

        full_control = (
            known is True
            and access_level in {"admin", "full_control"}
            and privacy_mode is False
        )

        current_user = self.state.get("current_user", "Unknown")

        if not known:
            current_user = "Unknown"

        return {
            "name": current_user,
            "current_user": current_user,
            "known": known,

            "accessLevel": access_level,
            "access_level": access_level,

            "privacyMode": privacy_mode,
            "privacy_mode": privacy_mode,

            "fullControl": full_control,
            "full_control": full_control,

            "faceCount": int(self.state.get("face_count", 0) or 0),
            "face_count": int(self.state.get("face_count", 0) or 0),

            "confidence": float(self.state.get("confidence", 0.0) or 0.0),
            "distance": self.state.get("distance"),

            "lastCheck": self.state.get("last_check_time"),
            "last_check_time": self.state.get("last_check_time"),

            "message": self.state.get("message", "No identity status available."),
        }


    def permissions_payload(self) -> dict:
        identity = self.public_identity_payload()

        known = bool(identity.get("known", False))
        access_level = identity.get("access_level", "locked")
        full_control = bool(identity.get("full_control", False))

        if not known or access_level == "locked":
            return {
                "canUseCamera": True,
                "canAnalyzeVision": False,
                "canUseVoice": False,
                "canTakeSnapshot": False,
                "canUseLiveBoxes": False,
                "canControlSystem": False,
                "canAccessMemory": False,
                "canDisablePrivacy": False,
                "canManageIdentity": False,
            }

        if full_control or access_level in {"admin", "full_control"}:
            return {
                "canUseCamera": True,
                "canAnalyzeVision": True,
                "canUseVoice": True,
                "canTakeSnapshot": True,
                "canUseLiveBoxes": True,
                "canControlSystem": True,
                "canAccessMemory": True,
                "canDisablePrivacy": True,
                "canManageIdentity": True,
            }

        if access_level == "user":
            return {
                "canUseCamera": True,
                "canAnalyzeVision": True,
                "canUseVoice": True,
                "canTakeSnapshot": True,
                "canUseLiveBoxes": True,
                "canControlSystem": False,
                "canAccessMemory": False,
                "canDisablePrivacy": False,
                "canManageIdentity": False,
            }

        return {
            "canUseCamera": True,
            "canAnalyzeVision": True,
            "canUseVoice": False,
            "canTakeSnapshot": False,
            "canUseLiveBoxes": True,
            "canControlSystem": False,
            "canAccessMemory": False,
            "canDisablePrivacy": False,
            "canManageIdentity": False,
        }


    def full_access_payload(self) -> dict:
        identity = self.public_identity_payload()
        permissions = self.permissions_payload()

        return {
            "success": True,
            "identity": identity,
            "permissions": permissions,

            # Compatibility with old frontend code
            "known": identity.get("known"),
            "granted": identity.get("known"),
            "name": identity.get("name"),
            "current_user": identity.get("current_user"),
            "access_level": identity.get("access_level"),
            "privacy_mode": identity.get("privacy_mode"),
            "full_control": identity.get("full_control"),
            "message": identity.get("message"),
            "face_count": identity.get("face_count"),
            "confidence": identity.get("confidence"),
            "distance": identity.get("distance"),
        }


    def has_permission(self, permission_name: str) -> bool:
        permissions = self.permissions_payload()
        return bool(permissions.get(permission_name, False))

    def set_auto_identity(self, enabled: bool) -> str:
        self.state["auto_enabled"] = enabled

        if enabled:
            self.auto_tick(force=True)
            return (
                "Auto identity is now enabled. "
                "SARAS will check identity automatically every few seconds."
            )

        return (
            "Auto identity is now disabled. "
            "SARAS will recognize faces only when you ask."
        )

    def has_full_control(self) -> bool:
        return (
            self.state.get("known") is True
            and self.state.get("access_level") == "full_control"
            and self.state.get("privacy_mode") is False
        )

    def access_denied_reply(self, command_name: str = "this command") -> str:
        return (
            f"Access denied. {command_name} requires a known authorized user. "
            "Privacy mode is active or no full-control user is detected."
        )

    def require_full_control(self, command_name: str = "this command") -> Optional[str]:
        self.auto_tick(force=True)

        if self.has_full_control():
            return None

        return self.access_denied_reply(command_name)

    def is_sensitive_text_command(self, message: str) -> bool:
        text = message.lower().strip()
        return any(text.startswith(command) for command in self.sensitive_commands)

    def is_access_question(self, message: str) -> bool:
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

    def is_face_question(self, message: str) -> bool:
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

    # =====================================================
    # Face Management
    # =====================================================

    def register_face(self, name: str) -> str:
        if self.face_identity is None:
            return "Face identity system is not available. Please check face_identity.py."

        frame = self.vision.get_current_frame()

        if frame is None:
            return "No camera frame is available. Please open the camera and try again."

        try:
            with self.lock:
                result = self.face_identity.register_from_frame(frame, name)

            self.auto_tick(force=True)
            return result.get("message", "Face registration completed.")

        except Exception as exc:
            return f"Face registration failed: {exc}"

    def delete_face(self, name: str) -> str:
        if self.face_identity is None:
            return "Face identity system is not available. Please check face_identity.py."

        try:
            with self.lock:
                result = self.face_identity.delete_face(name)

            self.auto_tick(force=True)
            return result.get("message", "Face deletion completed.")

        except Exception as exc:
            return f"Face deletion failed: {exc}"

    def list_known_faces_reply(self, human_list_func) -> str:
        if self.face_identity is None:
            return "Face identity system is not available. Please check face_identity.py."

        names = self.face_identity.list_known_faces()

        if not names:
            return "No known faces are registered yet."

        return f"Known registered users: {human_list_func(names)}."

    def face_status_reply(self, human_list_func) -> str:
        if self.face_identity is None:
            return "Face identity system is not available. Please check face_identity.py."

        status = self.face_identity.status()
        names = status.get("registered_users", [])
        last_result = status.get("last_result", {})

        users_text = human_list_func(names) if names else "no registered users"
        last_message = last_result.get("message", "No face recognition result yet.")

        return (
            f"Face identity system is active. Registered users: {users_text}. "
            f"Local only: yes. Cloud upload: no. Last result: {last_message}"
        )

    def handle_face_query(self, message: str, human_list_func) -> str:
        if self.face_identity is None:
            return "Face identity system is not available. Please check face_identity.py."

        text = message.lower().strip()

        if text in {"identity status", "privacy status", "who is authorized"}:
            return self.identity_reply()

        if text in {"auto identity on", "enable auto identity"}:
            return self.set_auto_identity(True)

        if text in {"auto identity off", "disable auto identity"}:
            return self.set_auto_identity(False)

        if text.startswith("register face "):
            existing_users = self.face_identity.list_known_faces()

            if existing_users:
                denial = self.require_full_control("register face")

                if denial is not None:
                    return denial

            name = message[len("register face "):].strip()

            if not name:
                return "Please provide a name. Example: register face Abdulrahman"

            return self.register_face(name)

        if text.startswith("delete face "):
            denial = self.require_full_control("delete face")

            if denial is not None:
                return denial

            name = message[len("delete face "):].strip()

            if not name:
                return "Please provide a name. Example: delete face Abdulrahman"

            return self.delete_face(name)

        if text in {"list known faces", "known faces"}:
            return self.list_known_faces_reply(human_list_func)

        if text == "face status":
            return self.face_status_reply(human_list_func)

        if text in {
            "recognize face",
            "who is in front of me",
            "who am i",
            "who is this",
            "identify face",
        }:
            return self.recognize_current_frame()

        return (
            "Face command not recognized. Try: register face Abdulrahman, "
            "recognize face, identity status, auto identity on, list known faces, "
            "delete face Abdulrahman, or face status."
        )