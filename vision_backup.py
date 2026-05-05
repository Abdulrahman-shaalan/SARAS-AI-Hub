import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


class SarasVision:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        analysis_dir: str = "static/analysis",
        min_confidence: float = 0.35,
        live_confidence: float = 0.38,
        min_box_area: int = 1800,
        smoothing_alpha: float = 0.60,
        detection_cache_ttl: float = 1.0,
        max_history: int = 10,
    ) -> None:
        self.model_path = model_path
        self.analysis_dir = analysis_dir
        os.makedirs(self.analysis_dir, exist_ok=True)

        self.model = YOLO(self.model_path)
        self.class_names = self.model.names

        self.min_confidence = min_confidence
        self.live_confidence = live_confidence
        self.min_box_area = min_box_area
        self.smoothing_alpha = smoothing_alpha
        self.detection_cache_ttl = detection_cache_ttl
        self.max_history = max_history

        self.last_analysis: Optional[Dict[str, Any]] = None
        self.last_frame: Optional[np.ndarray] = None

        self.previous_live_boxes: List[Dict[str, Any]] = []
        self.cached_live_boxes: List[Dict[str, Any]] = []
        self.cached_live_boxes_time: float = 0.0

    def set_current_frame(self, frame: np.ndarray) -> None:
        if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
            self.last_frame = frame.copy()

    def get_current_frame(self) -> Optional[np.ndarray]:
        if self.last_frame is None:
            return None
        return self.last_frame.copy()

    def analyze_current_frame(self) -> Dict[str, Any]:
        frame = self.get_current_frame()
        if frame is None:
            return self._empty_analysis("No frame available for analysis.")

        result = self._run_detection(frame, conf=self.min_confidence)
        detections = self._extract_detections(result, for_live=False)

        summary = self._build_scene_summary(detections)
        primary_object = self._get_primary_object(detections)
        confidence_level = self._confidence_level(detections)
        annotated_filename = self._save_annotated_image(frame, detections)

        analysis = {
            "status": "success",
            "summary": summary,
            "primary_object": primary_object,
            "confidence_level": confidence_level,
            "object_count": len(detections),
            "detections": detections,
            "annotated_image": annotated_filename,
        }

        self.last_analysis = analysis
        return analysis

    def get_last_analysis(self) -> Dict[str, Any]:
        if self.last_analysis is None:
            return self._empty_analysis("No previous analysis available.")
        return self.last_analysis

    def get_live_boxes(self) -> Dict[str, Any]:
        frame = self.get_current_frame()
        if frame is None:
            return {"status": "error", "message": "No frame available.", "detections": []}

        result = self._run_detection(frame, conf=self.live_confidence)
        raw_detections = self._extract_detections(result, for_live=True)

        smoothed = self._smooth_detections(raw_detections, self.previous_live_boxes)
        self.previous_live_boxes = smoothed

        now = time.time()
        if smoothed:
            self.cached_live_boxes = smoothed
            self.cached_live_boxes_time = now
            return {"status": "success", "detections": smoothed}

        if now - self.cached_live_boxes_time <= self.detection_cache_ttl:
            return {"status": "success", "detections": self.cached_live_boxes}

        return {"status": "success", "detections": []}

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

            detections.append(
                {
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
                }
            )

        detections.sort(key=lambda d: (d["confidence"], d["area"]), reverse=True)

        detections = self._remove_duplicate_person_boxes(detections)
        detections = self._remove_duplicate_same_label_boxes(detections)

        if for_live:
            detections = self._prioritize_live_detections(detections)

        return detections[: self.max_history]

    def _prioritize_live_detections(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        priority_labels = {
            "person": 5,
            "cell phone": 4,
            "laptop": 3,
            "tv": 3,
            "remote": 2,
            "bottle": 1,
            "cup": 1,
        }

        detections.sort(
            key=lambda d: (
                priority_labels.get(d["label"], 0),
                d["confidence"],
                d["area"]
            ),
            reverse=True
        )

        persons = []
        phones = []
        others = []

        for det in detections:
            if det["label"] == "person":
                persons.append(det)
            elif det["label"] == "cell phone":
                phones.append(det)
            else:
                if det["confidence"] >= 0.45:
                    others.append(det)

        return persons[:2] + phones[:1] + others[:2]

    def _remove_duplicate_person_boxes(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        persons = [d for d in detections if d["label"] == "person"]
        others = [d for d in detections if d["label"] != "person"]

        persons.sort(key=lambda d: (d["confidence"], d["area"]), reverse=True)

        filtered_persons = []
        for person in persons:
            duplicate = False
            for kept in filtered_persons:
                if self._iou(person, kept) > 0.25:
                    duplicate = True
                    break
            if not duplicate:
                filtered_persons.append(person)

        return filtered_persons + others

    def _remove_duplicate_same_label_boxes(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        filtered = []
        for det in detections:
            duplicate = False
            for kept in filtered:
                if det["label"] == kept["label"] and self._iou(det, kept) > 0.45:
                    duplicate = True
                    break
            if not duplicate:
                filtered.append(det)
        return filtered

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
                if prev["label"] != cur["label"]:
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

    def _build_scene_summary(self, detections: List[Dict[str, Any]]) -> str:
        if not detections:
            return "I could not confidently detect major objects in the current scene."

        labels = [d["label"] for d in detections]
        counts = self._count_labels(labels)

        primary = self._get_primary_object(detections)
        position = self._describe_position(detections[0])
        confidence = self._confidence_level(detections)

        elements = ", ".join(
            f"{count} {label}" if count > 1 else label
            for label, count in counts.items()
        )

        return (
            f"The current scene appears to contain {elements}. "
            f"The primary visible object is {primary} located {position}. "
            f"Overall confidence level is {confidence}."
        )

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

    def _describe_position(self, det: Dict[str, Any]) -> str:
        center_x = det["center_x"]
        center_y = det["center_y"]

        horizontal = "near the center"
        vertical = "in the mid-ground"

        if center_x < 320:
            horizontal = "near the left"
        elif center_x > 640:
            horizontal = "near the right"

        if center_y < 220:
            vertical = "in the upper area"
        elif center_y > 500:
            vertical = "in the lower area"

        return f"{horizontal} {vertical}"

    def _empty_analysis(self, summary: str) -> Dict[str, Any]:
        return {
            "status": "error",
            "summary": summary,
            "primary_object": "None",
            "confidence_level": "Low",
            "object_count": 0,
            "detections": [],
            "annotated_image": None,
        }

    def _save_annotated_image(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
    ) -> Optional[str]:
        if frame is None:
            return None

        annotated = frame.copy()

        for det in detections:
            self._draw_detection(annotated, det)

        filename = f"saras_analysis_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        output_path = os.path.join(self.analysis_dir, filename)
        cv2.imwrite(output_path, annotated)
        return filename

    def _draw_detection(self, image: np.ndarray, det: Dict[str, Any]) -> None:
        x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
        label = det["label"]
        conf = det["confidence"]

        color = self._label_color(label)
        text = f"{label} {conf:.2f}"

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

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
        return (80, 210, 255)