import json
import time
import os

class MetricsLogger:
    def __init__(self, session_id):
        self.session_id = session_id
        os.makedirs("logs", exist_ok=True)
        self.jsonl_path = os.path.join("logs", f"run_{session_id}.jsonl")
        self.metrics_summary_path = os.path.join("logs", f"metrics_{session_id}.json")
        
        self.total_tokens = 0
        self.tool_calls = 0
        self.errors_encountered = 0
        self.human_interventions = 0
        self.turns = 0
        self.start_time = time.time()
        
        # Keep a lightweight history for the LLM judge
        self.trajectory_summary = []
        
    def log_event(self, event_type, data):
        event = {
            "timestamp": time.time(),
            "type": event_type,
            **data
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
            
        # Add to trajectory summary for LLM judge (exclude heavy payloads)
        if event_type == "tool_call":
            self.trajectory_summary.append(f"Action: {data.get('name')}")
        elif event_type == "tool_result":
            status = "ERROR" if data.get("is_error") else "SUCCESS"
            self.trajectory_summary.append(f"Result: {status}")
        elif event_type == "text":
            text_preview = data.get("text", "")[:100].replace("\n", " ")
            self.trajectory_summary.append(f"Agent thought: {text_preview}...")

    def get_trajectory_summary(self):
        """Return a compressed string of the trajectory to fit in context window."""
        return "\n".join(self.trajectory_summary)
            
    def finish(self, success, summary):
        duration = time.time() - self.start_time
        metrics = {
            "session_id": self.session_id,
            "success": success,
            "summary": summary,
            "turns": self.turns,
            "total_tokens": self.total_tokens,
            "tool_calls": self.tool_calls,
            "errors_encountered": self.errors_encountered,
            "human_interventions": self.human_interventions,
            "duration_seconds": round(duration, 2)
        }
        with open(self.metrics_summary_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        return metrics
