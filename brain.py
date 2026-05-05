# brain.py
# Developed by Abdulrahman Shaalan

import time


class SarasBrain:
    def __init__(self):
        self.state = "IDLE"  # IDLE / SCANNING / FOCUSING / TRACKING
        self.focused_object = None
        self.last_seen_objects = []
        self.memory = []
        self.goal = None
        self.last_update_time = time.time()

    # =========================
    # 🧠 UPDATE VISION
    # =========================
    def update_vision(self, detected_objects):
        self.last_seen_objects = detected_objects

        # Save to memory (simple version)
        snapshot = {
            "time": time.time(),
            "objects": detected_objects.copy()
        }
        self.memory.append(snapshot)

        # Limit memory size
        if len(self.memory) > 20:
            self.memory.pop(0)

    # =========================
    # 🎯 SET GOAL
    # =========================
    def set_goal(self, goal_type, target=None):
        self.goal = {
            "type": goal_type,
            "target": target
        }

        if goal_type == "focus":
            self.state = "FOCUSING"
            self.focused_object = target

        elif goal_type == "track":
            self.state = "TRACKING"
            self.focused_object = target

    # =========================
    # 🧠 PROCESS QUERY
    # =========================
    def process_query(self, query):
        query = query.lower()

        # Focus command
        if "focus on" in query:
            target = query.split("focus on")[-1].strip()
            self.set_goal("focus", target)
            return f"I am now focusing on {target}"

        # Track command
        if "track" in query:
            target = query.split("track")[-1].strip()
            self.set_goal("track", target)
            return f"I am now tracking {target}"

        # What do you see
        if "what do you see" in query:
            if not self.last_seen_objects:
                return "I don't see anything yet"

            counts = {}
            for obj in self.last_seen_objects:
                counts[obj] = counts.get(obj, 0) + 1

            description = ", ".join([f"{v} {k}" for k, v in counts.items()])
            return f"I can see {description}"

        # What is focus
        if "what is the focus" in query:
            if self.focused_object:
                return f"I am focusing on {self.focused_object}"
            return "I am not focusing on anything"

        # Memory
        if "do you remember" in query:
            if not self.memory:
                return "I don't remember anything yet"

            last = self.memory[-1]["objects"]
            return f"I remember seeing: {', '.join(last)}"

        return "I am thinking..."

    # =========================
    # 📊 GET STATUS
    # =========================
    def get_status(self):
        return {
            "state": self.state,
            "focus": self.focused_object,
            "goal": self.goal,
            "visible_objects": self.last_seen_objects,
            "memory_size": len(self.memory)
        }