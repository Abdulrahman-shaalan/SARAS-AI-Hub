# face_identity.py
# Developed by Abdulrahman Shaalan

import os
import pickle
import time
from typing import Dict, List, Optional, Tuple

import cv2
import face_recognition
import numpy as np


class SarasFaceIdentity:
    """
    Local face identity system for SARAS AI HUB.

    Features:
    - Register a user's face from the current camera frame.
    - Store multiple samples for the same person.
    - Recognize a known face safely.
    - Reduce wrong-name recognition using distance margin checking.
    - Delete a registered face.
    - List all registered faces.
    - Store face encodings locally only.
    - No cloud upload.
    """

    def __init__(
        self,
        database_path: str = "data/known_faces.dat",
        tolerance: float = 0.45,
        detection_model: str = "hog",
        resize_width: int = 320,
    ):
        """
        Args:
            database_path:
                Local file path where face encodings are stored.

            tolerance:
                Matching threshold.
                Lower value = stricter matching.
                Recommended balanced range: 0.54 - 0.58.

            detection_model:
                "hog" is lighter and works on CPU.
                "cnn" is heavier and needs more resources.

            resize_width:
                Frame is resized before recognition to reduce CPU load.
        """
        self.database_path = database_path
        self.tolerance = float(tolerance)
        self.detection_model = detection_model
        self.resize_width = int(resize_width)

        self.known_names: List[str] = []
        self.known_encodings: List[np.ndarray] = []

        self.last_result: Dict = {
            "known": False,
            "name": "Unknown",
            "access_level": "limited",
            "privacy_mode": True,
            "face_count": 0,
            "confidence": 0.0,
            "distance": None,
            "message": "No face recognition result yet.",
            "timestamp": None,
        }

        self._ensure_database_folder()
        self._load_database()

    # =====================================================
    # Database Helpers
    # =====================================================

    def _ensure_database_folder(self) -> None:
        folder = os.path.dirname(os.path.abspath(self.database_path))

        if folder:
            os.makedirs(folder, exist_ok=True)

    def _load_database(self) -> None:
        """
        Load known face encodings from local database file.
        """
        if not os.path.exists(self.database_path):
            self.known_names = []
            self.known_encodings = []
            self._save_database()
            return

        try:
            with open(self.database_path, "rb") as file:
                data = pickle.load(file)

            names = data.get("names", [])
            encodings = data.get("encodings", [])

            self.known_names = []
            self.known_encodings = []

            for name, encoding in zip(names, encodings):
                clean_name = self._clean_name(name)

                if not clean_name:
                    continue

                arr = np.asarray(encoding, dtype=np.float64)

                if arr.shape == (128,):
                    self.known_names.append(clean_name)
                    self.known_encodings.append(arr)

        except Exception as exc:
            print(f"[face_identity] Failed to load database: {exc}")
            self.known_names = []
            self.known_encodings = []

    def _save_database(self) -> None:
        """
        Save known face encodings locally.
        """
        self._ensure_database_folder()

        data = {
            "names": self.known_names,
            "encodings": self.known_encodings,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "version": 2,
        }

        with open(self.database_path, "wb") as file:
            pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)

    # =====================================================
    # Frame Helpers
    # =====================================================

    def _clean_name(self, name: str) -> str:
        clean = str(name or "").strip()
        clean = clean.replace("\n", " ").replace("\r", " ")
        clean = " ".join(clean.split())
        return clean

    def _prepare_frame(self, frame) -> Optional[np.ndarray]:
        """
        Prepare OpenCV BGR frame for face_recognition.
        face_recognition expects RGB.
        """
        if frame is None:
            return None

        if not isinstance(frame, np.ndarray):
            return None

        if frame.size == 0:
            return None

        try:
            working = frame.copy()
            height, width = working.shape[:2]

            if width <= 0 or height <= 0:
                return None

            if self.resize_width and width > self.resize_width:
                scale = self.resize_width / float(width)
                new_height = int(height * scale)

                working = cv2.resize(
                    working,
                    (self.resize_width, new_height),
                    interpolation=cv2.INTER_AREA,
                )

            rgb_frame = cv2.cvtColor(working, cv2.COLOR_BGR2RGB)
            return rgb_frame

        except Exception as exc:
            print(f"[face_identity] Frame preparation error: {exc}")
            return None

    def _extract_face_encodings(
        self,
        frame,
    ) -> Tuple[List[Tuple[int, int, int, int]], List[np.ndarray]]:
        """
        Detect faces and extract encodings.

        Returns:
            locations:
                Face bounding boxes in CSS order:
                top, right, bottom, left

            encodings:
                128-dimensional face encodings
        """
        rgb_frame = self._prepare_frame(frame)

        if rgb_frame is None:
            return [], []

        try:
            locations = face_recognition.face_locations(
                rgb_frame,
                model=self.detection_model,
            )

            if not locations:
                return [], []

            encodings = face_recognition.face_encodings(
                rgb_frame,
                known_face_locations=locations,
            )

            return locations, encodings

        except Exception as exc:
            print(f"[face_identity] Encoding extraction error: {exc}")
            return [], []

    def _select_largest_face(
        self,
        locations: List[Tuple[int, int, int, int]],
        encodings: List[np.ndarray],
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[np.ndarray]]:
        """
        Select the largest visible face.

        This helps avoid saving the wrong small/background face.
        """
        if not locations or not encodings:
            return None, None

        areas = []

        for loc in locations:
            top, right, bottom, left = loc
            width = max(0, right - left)
            height = max(0, bottom - top)
            areas.append(width * height)

        if not areas:
            return None, None

        best_index = int(np.argmax(areas))

        if best_index >= len(encodings):
            return None, None

        return locations[best_index], encodings[best_index]

    # =====================================================
    # Result Helpers
    # =====================================================

    def _set_result(
        self,
        known: bool,
        name: str,
        face_count: int,
        confidence: float,
        distance: Optional[float],
        message: str,
    ) -> Dict:
        result = {
            "known": bool(known),
            "name": name if known else "Unknown",
            "access_level": "full_control" if known else "limited",
            "privacy_mode": False if known else True,
            "face_count": int(face_count),
            "confidence": float(confidence),
            "distance": distance,
            "message": message,
            "timestamp": time.strftime("%H:%M:%S"),
        }

        self.last_result = result
        return result

    def _distance_to_confidence(self, distance: Optional[float]) -> float:
        """
        Convert face distance into a user-friendly score.

        face_distance is not a probability.
        Lower distance means more similar.
        """
        if distance is None:
            return 0.0

        try:
            distance = float(distance)
        except Exception:
            return 0.0

        confidence = 1.0 - (distance / max(self.tolerance * 2.0, 0.01))
        confidence = max(0.0, min(1.0, confidence))

        return round(confidence, 2)

    def _group_best_distances_by_name(
        self,
        distances,
    ) -> Dict[str, float]:
        """
        For each registered name, keep only the best distance.

        This is important because one person can have multiple samples.
        """
        grouped: Dict[str, float] = {}

        for name, distance in zip(self.known_names, distances):
            clean_name = self._clean_name(name)

            if not clean_name:
                continue

            distance_value = float(distance)

            if clean_name not in grouped:
                grouped[clean_name] = distance_value
            else:
                grouped[clean_name] = min(grouped[clean_name], distance_value)

        return grouped

    # =====================================================
    # Public API
    # =====================================================

    def register_from_frame(self, frame, name: str) -> Dict:
        """
        Register the largest visible face in the frame.

        This version appends samples for the same person instead of replacing them.
        This improves accuracy because each user can have multiple face encodings.
        """
        clean_name = self._clean_name(name)

        if not clean_name:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=0,
                confidence=0.0,
                distance=None,
                message="Please provide a valid name.",
            )

        locations, encodings = self._extract_face_encodings(frame)
        face_count = len(encodings)

        if face_count == 0:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=0,
                confidence=0.0,
                distance=None,
                message="No face detected. Please look at the camera and try again.",
            )

        if face_count > 1:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=face_count,
                confidence=0.0,
                distance=None,
                message=(
                    f"{face_count} faces detected. "
                    "Please register only one person at a time."
                ),
            )

        _, selected_encoding = self._select_largest_face(locations, encodings)

        if selected_encoding is None:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=face_count,
                confidence=0.0,
                distance=None,
                message="Could not extract a clear face encoding. Please try again.",
            )

        selected_encoding = np.asarray(selected_encoding, dtype=np.float64)

        duplicate_name = None
        duplicate_distance = None

        if self.known_encodings:
            distances = face_recognition.face_distance(
                self.known_encodings,
                selected_encoding,
            )

            if len(distances) > 0:
                grouped = self._group_best_distances_by_name(distances)
                ranked = sorted(grouped.items(), key=lambda item: item[1])

                if ranked:
                    best_name, best_distance = ranked[0]

                    strict_duplicate_threshold = min(float(self.tolerance), 0.52)

                    if best_distance <= strict_duplicate_threshold:
                        duplicate_name = best_name
                        duplicate_distance = float(best_distance)

        if duplicate_name and duplicate_name.lower() != clean_name.lower():
            confidence = self._distance_to_confidence(duplicate_distance)

            return self._set_result(
                known=True,
                name=duplicate_name,
                face_count=face_count,
                confidence=confidence,
                distance=round(float(duplicate_distance), 4),
                message=(
                    f"This face looks very close to {duplicate_name}. "
                    f"Registration as {clean_name} was stopped to prevent wrong enrollment."
                ),
            )

        self.known_names.append(clean_name)
        self.known_encodings.append(selected_encoding)
        self._save_database()

        sample_count = sum(
            1 for existing_name in self.known_names
            if existing_name.lower() == clean_name.lower()
        )

        return self._set_result(
            known=True,
            name=clean_name,
            face_count=face_count,
            confidence=1.0,
            distance=0.0,
            message=f"Face sample {sample_count} registered successfully for {clean_name}.",
        )

    def recognize_from_frame(self, frame) -> Dict:
        """
        Recognize the largest visible face in the frame.

        Safer recognition:
        - Uses multiple encodings per person.
        - Groups distances by name.
        - Requires a clear margin between best and second-best user.
        - If uncertain, returns Unknown instead of a wrong name.
        """
        locations, encodings = self._extract_face_encodings(frame)
        face_count = len(encodings)

        if face_count == 0:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=0,
                confidence=0.0,
                distance=None,
                message="No face detected. Privacy mode is active.",
            )

        if not self.known_encodings:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=face_count,
                confidence=0.0,
                distance=None,
                message="No known faces are registered yet. Privacy mode is active.",
            )

        _, selected_encoding = self._select_largest_face(locations, encodings)

        if selected_encoding is None:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=face_count,
                confidence=0.0,
                distance=None,
                message="Could not extract a clear face encoding. Privacy mode is active.",
            )

        selected_encoding = np.asarray(selected_encoding, dtype=np.float64)

        distances = face_recognition.face_distance(
            self.known_encodings,
            selected_encoding,
        )

        if len(distances) == 0:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=face_count,
                confidence=0.0,
                distance=None,
                message="No valid known face encodings found. Privacy mode is active.",
            )

        grouped = self._group_best_distances_by_name(distances)

        if not grouped:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=face_count,
                confidence=0.0,
                distance=None,
                message="No valid registered users found. Privacy mode is active.",
            )

        ranked = sorted(grouped.items(), key=lambda item: item[1])

        best_name, best_distance = ranked[0]
        second_distance = ranked[1][1] if len(ranked) > 1 else None

        best_distance = float(best_distance)
        confidence = self._distance_to_confidence(best_distance)

        # The margin prevents wrong names when two people are too close in distance.
        required_margin = 0.045

        if second_distance is not None:
            distance_gap = float(second_distance) - best_distance
        else:
            distance_gap = 1.0

        if best_distance <= self.tolerance and distance_gap >= required_margin:
            return self._set_result(
                known=True,
                name=best_name,
                face_count=face_count,
                confidence=confidence,
                distance=round(best_distance, 4),
                message=(
                    f"Known user detected: {best_name}. "
                    "Access level: full control. Privacy mode: off."
                ),
            )

        if best_distance <= self.tolerance and distance_gap < required_margin:
            return self._set_result(
                known=False,
                name="Unknown",
                face_count=face_count,
                confidence=confidence,
                distance=round(best_distance, 4),
                message=(
                    "Face detected, but the match is ambiguous. "
                    f"Closest user is {best_name}, distance {best_distance:.3f}, "
                    "but another user is too close. Privacy mode remains active."
                ),
            )

        return self._set_result(
            known=False,
            name="Unknown",
            face_count=face_count,
            confidence=confidence,
            distance=round(best_distance, 4),
            message=(
                "Unknown person detected. Privacy mode active. "
                f"Closest distance was {best_distance:.2f}, which is above the secure threshold."
            ),
        )

    def delete_face(self, name: str) -> Dict:
        """
        Delete all samples for a registered person.
        """
        clean_name = self._clean_name(name)

        if not clean_name:
            return {
                "success": False,
                "message": "Please provide a valid name.",
            }

        new_names = []
        new_encodings = []
        deleted_count = 0

        for existing_name, encoding in zip(self.known_names, self.known_encodings):
            if existing_name.lower() == clean_name.lower():
                deleted_count += 1
                continue

            new_names.append(existing_name)
            new_encodings.append(encoding)

        if deleted_count == 0:
            return {
                "success": False,
                "message": f"No face samples found for {clean_name}.",
            }

        self.known_names = new_names
        self.known_encodings = new_encodings
        self._save_database()

        self.last_result = {
            "known": False,
            "name": "Unknown",
            "access_level": "limited",
            "privacy_mode": True,
            "face_count": 0,
            "confidence": 0.0,
            "distance": None,
            "message": f"Deleted {deleted_count} face sample(s) for {clean_name}.",
            "timestamp": time.strftime("%H:%M:%S"),
        }

        return {
            "success": True,
            "deleted": True,
            "deleted_count": deleted_count,
            "name": clean_name,
            "message": f"Deleted {deleted_count} face sample(s) for {clean_name}.",
        }

    def delete_identity(self, name: str) -> Dict:
        """
        Alias for compatibility with saras_app.py.
        """
        return self.delete_face(name)

    def remove_face(self, name: str) -> Dict:
        """
        Alias for compatibility with saras_app.py.
        """
        return self.delete_face(name)

    def remove_identity(self, name: str) -> Dict:
        """
        Alias for compatibility with saras_app.py.
        """
        return self.delete_face(name)

    def delete_user(self, name: str) -> Dict:
        """
        Alias for compatibility with saras_app.py.
        """
        return self.delete_face(name)

    def remove_user(self, name: str) -> Dict:
        """
        Alias for compatibility with saras_app.py.
        """
        return self.delete_face(name)

    def list_known_faces(self) -> List[str]:
        """
        Return unique registered names.
        """
        unique_names = []

        for name in self.known_names:
            clean_name = self._clean_name(name)

            if not clean_name:
                continue

            if clean_name not in unique_names:
                unique_names.append(clean_name)

        return unique_names

    def count_samples_by_name(self) -> Dict[str, int]:
        """
        Return sample count per registered person.
        """
        counts: Dict[str, int] = {}

        for name in self.known_names:
            clean_name = self._clean_name(name)

            if not clean_name:
                continue

            counts[clean_name] = counts.get(clean_name, 0) + 1

        return counts

    def status(self) -> Dict:
        """
        Return face identity system status.
        """
        sample_counts = self.count_samples_by_name()
        registered_users = list(sample_counts.keys())

        return {
            "available": True,
            "local_only": True,
            "cloud_upload": False,
            "database_path": self.database_path,
            "registered_users": registered_users,
            "registered_count": len(registered_users),
            "total_samples": len(self.known_encodings),
            "sample_counts": sample_counts,
            "tolerance": self.tolerance,
            "detection_model": self.detection_model,
            "resize_width": self.resize_width,
            "last_result": self.last_result,
            "updated_at": time.strftime("%H:%M:%S"),
        }