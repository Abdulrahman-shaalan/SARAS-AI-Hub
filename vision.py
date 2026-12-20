import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


class SarasVision:
    """
    Improved computer vision engine for:
    - live camera object detection
    - stable live boxes
    - full-scene analysis
    - better duplicate filtering
    - object position understanding
    - stronger focus mode support
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        analysis_dir: str = "static/analysis",
        min_confidence: float = 0.35,
        live_confidence: float = 0.38,
        min_box_area: int = 1600,
        smoothing_alpha: float = 0.60,
        detection_cache_ttl: float = 1.0,
        max_history: int = 12,
    ) -> None:
        self.model_path = model_path
        self.analysis_dir = analysis_dir
        os.makedirs(self.analysis_dir, exist_ok=True)

        self.model = YOLO(self.model_path)
        self.class_names = self.model.names

        self.min_confidence = min_confidence
        self.live_confidence = live_confidence
        # People are the main target, so they keep the lower threshold.
        # Other objects need more confidence to cut false positives
        # (e.g. striped fabric detected as a "tie").
        self.object_confidence = float(os.getenv("SARAS_OBJECT_CONFIDENCE", "0.45"))
        # Stricter thresholds for labels that are often false positives,
        # e.g. SARAS_LABEL_CONFIDENCE="tie:0.70,remote:0.60".
        self.label_confidence = self._parse_label_confidence(
            os.getenv("SARAS_LABEL_CONFIDENCE", "tie:0.70")
        )
        self.min_box_area = min_box_area
        self.smoothing_alpha = smoothing_alpha
        self.detection_cache_ttl = detection_cache_ttl
        self.max_history = max_history

        self.last_analysis: Optional[Dict[str, Any]] = None
        self.last_frame: Optional[np.ndarray] = None
        self.last_frame_time: float = 0.0
        self.frame_lock = threading.Lock()

        self.previous_live_boxes: List[Dict[str, Any]] = []
        self.cached_live_boxes: List[Dict[str, Any]] = []
        self.cached_live_boxes_time: float = 0.0

    # =========================================================
    # Public API
    # =========================================================

    def set_current_frame(self, frame: np.ndarray) -> None:
        if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
            with self.frame_lock:
                self.last_frame = frame.copy()
                self.last_frame_time = time.time()

    def get_current_frame(self) -> Optional[np.ndarray]:
        with self.frame_lock:
            if self.last_frame is None:
                return None
            return self.last_frame.copy()

    def get_frame_age(self) -> Optional[float]:
        """
        Return the age in seconds of the last stored frame.
        Returns None if no frame has ever been stored.
        """
        if not self.last_frame_time:
            return None
        return time.time() - self.last_frame_time

    def get_last_analysis(self) -> Dict[str, Any]:
        if self.last_analysis is None:
            return self._empty_analysis("No previous analysis available.")
        return self.last_analysis

    def analyze_current_frame(self, focus_target: Optional[str] = None) -> Dict[str, Any]:
        frame = self.get_current_frame()
        if frame is None:
            return self._empty_analysis("No frame available for analysis.")

        result = self._run_detection(frame, conf=self.min_confidence)
        detections = self._extract_detections(result, for_live=False)

        detections, focus_found = self._apply_focus_priority(detections, focus_target)

        summary = self._build_scene_summary(detections, focus_target=focus_target, focus_found=focus_found)
        primary_object = self._get_primary_object(detections)
        confidence_level = self._confidence_level(detections)
        annotated_filename = self._save_annotated_image(frame, detections, focus_target=focus_target)

        analysis = {
            "status": "success",
            "summary": summary,
            "primary_object": primary_object,
            "confidence_level": confidence_level,
            "object_count": len(detections),
            "detections": detections,
            "annotated_image": annotated_filename,
            "focus_target": focus_target,
            "focus_found": focus_found,
        }

        self.last_analysis = analysis
        return analysis

    def get_live_boxes(self, focus_target: Optional[str] = None) -> Dict[str, Any]:
        frame = self.get_current_frame()
        if frame is None:
            return {"status": "error", "message": "No frame available.", "detections": []}

        result = self._run_detection(frame, conf=self.live_confidence)
        current = self._extract_detections(result, for_live=True)

        current, _ = self._apply_focus_priority(current, focus_target)
        smoothed = self._smooth_detections(current, self.previous_live_boxes)
        self.previous_live_boxes = smoothed

        now = time.time()
        if smoothed:
            self.cached_live_boxes = smoothed
            self.cached_live_boxes_time = now
            return {"status": "success", "detections": smoothed}

        if now - self.cached_live_boxes_time <= self.detection_cache_ttl:
            return {"status": "success", "detections": self.cached_live_boxes}

        return {"status": "success", "detections": []}

    # =========================================================
    # Confidence thresholds
    # =========================================================

    @staticmethod
    def _parse_label_confidence(raw: str) -> Dict[str, float]:
        """Parse "tie:0.70,remote:0.60" into {"tie": 0.7, "remote": 0.6}."""
        result: Dict[str, float] = {}
        for part in str(raw or "").split(","):
            if ":" not in part:
                continue
            label, value = part.split(":", 1)
            label = label.strip().lower()
            try:
                result[label] = float(value.strip())
            except ValueError:
                print(f"[SarasVision] Ignoring bad SARAS_LABEL_CONFIDENCE entry: {part!r}")
        return result

    def _min_confidence_for(self, label: str) -> float:
        """People keep the base threshold; other objects need more confidence."""
        key = str(label or "").lower()
        if key in self.label_confidence:
            return self.label_confidence[key]
        if key == "person":
            return 0.0  # already filtered by the conf passed to predict()
        return self.object_confidence

    # =========================================================
    # Core detection
    # =========================================================

    def _run_detection(self, frame: np.ndarray, conf: float) -> Any:
        return self.model.predict(
            source=frame,
            conf=conf,
            verbose=False,
            imgsz=960
        )[0]

    def _extract_detections(self, result: Any, for_live: bool = False) -> List[Dict[str, Any]]:
        detections: List[Dict[str, Any]] = []

        if result.boxes is None:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(boxes, confs, clss):
            x1, y1, x2, y2 = [int(v) for v in box]
            width = max(0, x2 - x1)
            height = max(0, y2 - y1)
            area = width * height

            if area < self.min_box_area:
                continue

            label = self.class_names.get(int(cls_id), str(cls_id))

            if float(conf) < self._min_confidence_for(label):
                continue

            detection = {
                "label": label,
                "confidence": float(conf),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": width,
                "height": height,
                "area": area,
                "center_x": int((x1 + x2) / 2),
                "center_y": int((y1 + y2) / 2),
                "position": self._describe_position_from_box(x1, y1, x2, y2),
            }
            detections.append(detection)

        detections.sort(
            key=lambda d: (self._label_priority(d["label"]), d["confidence"], d["area"]),
            reverse=True
        )

        detections = self._remove_duplicate_same_label_boxes(detections)
        detections = self._remove_duplicate_person_boxes(detections)

        if for_live:
            detections = self._prioritize_live_detections(detections)
        else:
            detections = self._prioritize_analysis_detections(detections)

        return detections[: self.max_history]

    # =========================================================
    # Focus mode
    # =========================================================

    def _apply_focus_priority(
        self,
        detections: List[Dict[str, Any]],
        focus_target: Optional[str]
    ) -> Tuple[List[Dict[str, Any]], bool]:
        if not focus_target or not detections:
            return detections, False

        target = self._normalize_label(focus_target)

        focused = [d for d in detections if self._normalize_label(d["label"]) == target]
        others = [d for d in detections if self._normalize_label(d["label"]) != target]

        if not focused:
            return detections, False

        focused.sort(key=lambda d: (d["confidence"], d["area"]), reverse=True)
        return focused + others, True

    # =========================================================
    # Prioritization
    # =========================================================

    def _label_priority(self, label: str) -> int:
        priorities = {
            "person": 10,
            "cell phone": 9,
            "laptop": 8,
            "tv": 7,
            "remote": 6,
            "bottle": 5,
            "cup": 4,
            "chair": 4,
            "couch": 4,
            "book": 3,
            "backpack": 3,
            "handbag": 3,
        }
        return priorities.get(label.lower(), 1)

    def _prioritize_live_detections(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        persons: List[Dict[str, Any]] = []
        phones: List[Dict[str, Any]] = []
        important: List[Dict[str, Any]] = []
        others: List[Dict[str, Any]] = []

        for det in detections:
            label = det["label"].lower()
            if label == "person":
                persons.append(det)
            elif label == "cell phone":
                phones.append(det)
            elif label in {"laptop", "tv", "remote", "bottle", "chair", "couch"}:
                important.append(det)
            else:
                if det["confidence"] >= 0.50:
                    others.append(det)

        return persons[:2] + phones[:1] + important[:2] + others[:1]

    def _prioritize_analysis_detections(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        strong = [d for d in detections if d["confidence"] >= 0.40]
        return strong if strong else detections

    # =========================================================
    # Duplicate filtering
    # =========================================================

    def _remove_duplicate_person_boxes(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        persons = [d for d in detections if d["label"].lower() == "person"]
        others = [d for d in detections if d["label"].lower() != "person"]

        persons.sort(key=lambda d: (d["confidence"], d["area"]), reverse=True)

        filtered_persons: List[Dict[str, Any]] = []
        for person in persons:
            duplicate = False
            for kept in filtered_persons:
                if self._iou(person, kept) > 0.25:
                    duplicate = True
                    break
                if self._center_distance(person, kept) < 80 and abs(person["area"] - kept["area"]) < 15000:
                    duplicate = True
                    break
            if not duplicate:
                filtered_persons.append(person)

        return filtered_persons + others

    def _remove_duplicate_same_label_boxes(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        filtered: List[Dict[str, Any]] = []
        for det in detections:
            duplicate = False
            for kept in filtered:
                same_label = det["label"].lower() == kept["label"].lower()
                if same_label and self._iou(det, kept) > 0.45:
                    duplicate = True
                    break
            if not duplicate:
                filtered.append(det)
        return filtered

    # =========================================================
    # Live smoothing
    # =========================================================

    def _smooth_detections(
        self,
        current: List[Dict[str, Any]],
        previous: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not current:
            return []

        if not previous:
            return current

        smoothed: List[Dict[str, Any]] = []
        used_previous = set()

        for cur in current:
            best_idx = None
            best_distance = float("inf")

            for idx, prev in enumerate(previous):
                if idx in used_previous:
                    continue
                if prev["label"].lower() != cur["label"].lower():
                    continue

                dist = self._center_distance(cur, prev)
                if dist < best_distance:
                    best_distance = dist
                    best_idx = idx

            if best_idx is not None and best_distance < 160:
                prev = previous[best_idx]
                used_previous.add(best_idx)
                smoothed.append(self._blend_boxes(prev, cur))
            else:
                smoothed.append(cur)

        return smoothed

    def _blend_boxes(self, prev: Dict[str, Any], cur: Dict[str, Any]) -> Dict[str, Any]:
        a = self.smoothing_alpha

        x1 = int(prev["x1"] * a + cur["x1"] * (1 - a))
        y1 = int(prev["y1"] * a + cur["y1"] * (1 - a))
        x2 = int(prev["x2"] * a + cur["x2"] * (1 - a))
        y2 = int(prev["y2"] * a + cur["y2"] * (1 - a))

        width = max(0, x2 - x1)
        height = max(0, y2 - y1)
        area = width * height

        return {
            "label": cur["label"],
            "confidence": round(prev["confidence"] * a + cur["confidence"] * (1 - a), 3),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "width": width,
            "height": height,
            "area": area,
            "center_x": int((x1 + x2) / 2),
            "center_y": int((y1 + y2) / 2),
            "position": self._describe_position_from_box(x1, y1, x2, y2),
        }

    @staticmethod
    def _center_distance(a: Dict[str, Any], b: Dict[str, Any]) -> float:
        dx = a["center_x"] - b["center_x"]
        dy = a["center_y"] - b["center_y"]
        return float((dx * dx + dy * dy) ** 0.5)

    def _iou(self, a: Dict[str, Any], b: Dict[str, Any]) -> float:
        x_left = max(a["x1"], b["x1"])
        y_top = max(a["y1"], b["y1"])
        x_right = min(a["x2"], b["x2"])
        y_bottom = min(a["y2"], b["y2"])

        if x_right <= x_left or y_bottom <= y_top:
            return 0.0

        intersection = (x_right - x_left) * (y_bottom - y_top)
        union = a["area"] + b["area"] - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    # =========================================================
    # Scene understanding
    # =========================================================

    def _describe_position_from_box(self, x1: int, y1: int, x2: int, y2: int) -> str:
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)

        if center_x < 320:
            horizontal = "left"
        elif center_x > 640:
            horizontal = "right"
        else:
            horizontal = "center"

        if center_y < 220:
            vertical = "upper"
        elif center_y > 500:
            vertical = "lower"
        else:
            vertical = "middle"

        return f"{horizontal}-{vertical}"

    def _build_scene_summary(
        self,
        detections: List[Dict[str, Any]],
        focus_target: Optional[str] = None,
        focus_found: bool = False,
    ) -> str:
        focus_name = self._human_name(focus_target) if focus_target else None

        if not detections:
            if focus_name:
                return f"I am currently focused on {focus_name}, but I do not confidently detect any major objects in the current scene."
            return "I could not confidently detect major objects in the current scene."

        counts = self._count_labels([d["label"] for d in detections])
        primary = self._get_primary_object(detections)
        primary_det = detections[0]
        primary_position = self._human_position(primary_det)
        confidence = self._confidence_level(detections)
        items_text = self._human_counts_text(counts)

        if focus_name and focus_found:
            return (
                f"I am currently focused on {focus_name}. "
                f"I can see {items_text}. "
                f"The focused object appears {primary_position}. "
                f"Overall confidence is {confidence}."
            )

        if focus_name and not focus_found:
            return (
                f"I am currently focused on {focus_name}, but I do not detect it right now. "
                f"I can still see {items_text}. "
                f"The main visible object is {self._human_name(primary)} {primary_position}. "
                f"Overall confidence is {confidence}."
            )

        return (
            f"I can see {items_text}. "
            f"The main object is {self._human_name(primary)} {primary_position}. "
            f"Overall confidence is {confidence}."
        )

    def _human_counts_text(self, counts: Dict[str, int]) -> str:
        parts: List[str] = []
        for label, count in counts.items():
            human_label = self._pluralize_label(self._human_name(label), count)
            if count == 1:
                parts.append(f"1 {human_label}")
            else:
                parts.append(f"{count} {human_label}")
        return ", ".join(parts)

    def _pluralize_label(self, label: str, count: int) -> str:
        if count == 1:
            return label
        if label.lower() == "person":
            return "people"
        return f"{label}s"

    def _human_position(self, det: Dict[str, Any]) -> str:
        position = det.get("position", "center-middle")
        horizontal, vertical = position.split("-")

        horizontal_map = {
            "left": "on the left side",
            "center": "near the center",
            "right": "on the right side",
        }
        vertical_map = {
            "upper": "in the upper area",
            "middle": "in the middle area",
            "lower": "in the lower area",
        }

        return f"{horizontal_map.get(horizontal, 'near the center')}, {vertical_map.get(vertical, 'in the middle area')}"

    def _get_primary_object(self, detections: List[Dict[str, Any]]) -> str:
        if not detections:
            return "None"
        return detections[0]["label"]

    def _confidence_level(self, detections: List[Dict[str, Any]]) -> str:
        if not detections:
            return "Low"

        avg_conf = sum(d["confidence"] for d in detections) / len(detections)

        if avg_conf >= 0.75:
            return "High"
        if avg_conf >= 0.50:
            return "Medium"
        return "Low"

    @staticmethod
    def _count_labels(labels: List[str]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
        return counts

    @staticmethod
    def _normalize_label(label: Optional[str]) -> str:
        return (label or "").lower().strip().replace("_", " ")

    @staticmethod
    def _human_name(label: Optional[str]) -> str:
        normalized = SarasVision._normalize_label(label)
        if normalized == "cell phone":
            return "phone"
        return normalized if normalized else "None"

    def _empty_analysis(self, summary: str) -> Dict[str, Any]:
        return {
            "status": "error",
            "summary": summary,
            "primary_object": "None",
            "confidence_level": "Low",
            "object_count": 0,
            "detections": [],
            "annotated_image": None,
            "focus_target": None,
            "focus_found": False,
        }

    # =========================================================
    # Annotated output
    # =========================================================

    def _save_annotated_image(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        focus_target: Optional[str] = None,
    ) -> Optional[str]:
        if frame is None:
            return None

        annotated = frame.copy()
        focus_norm = self._normalize_label(focus_target) if focus_target else None

        for det in detections:
            is_focus = focus_norm is not None and self._normalize_label(det["label"]) == focus_norm
            self._draw_detection(annotated, det, is_focus=is_focus)

        filename = f"saras_analysis_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        output_path = os.path.join(self.analysis_dir, filename)
        cv2.imwrite(output_path, annotated)
        return filename

    def _draw_detection(self, image: np.ndarray, det: Dict[str, Any], is_focus: bool = False) -> None:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        label = det["label"]
        conf = det["confidence"]

        color = (0, 255, 255) if is_focus else self._label_color(label)
        text = f"{label} {conf:.2f}"
        if is_focus:
            text = f"FOCUS: {text}"

        thickness = 3 if is_focus else 2
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_bg_y1 = max(0, y1 - text_h - 10)
        text_bg_y2 = y1

        cv2.rectangle(
            image,
            (x1, text_bg_y1),
            (x1 + text_w + 12, text_bg_y2),
            color,
            -1,
        )
        cv2.putText(
            image,
            text,
            (x1 + 6, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (10, 16, 25),
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def _label_color(label: str) -> Tuple[int, int, int]:
        label = label.lower()

        if label == "person":
            return (255, 210, 80)
        if label == "cell phone":
            return (255, 140, 80)
        if label in {"tv", "laptop", "remote"}:
            return (120, 220, 255)
        if label in {"chair", "couch"}:
            return (140, 255, 180)
        if label in {"bottle", "cup"}:
            return (180, 220, 120)

        return (80, 210, 255)