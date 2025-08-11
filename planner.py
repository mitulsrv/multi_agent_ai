import asyncio
import json
from graph import build_graph

class Planner:
    def __init__(self, memory):
        self.memory = memory
        self.session_queues = {}
        self.graph = build_graph(memory, self.publish_event)

    async def handle_user_message(self, session_id: str, text: str):
        if not session_id or not text:
            raise ValueError("session_id and text are required")
            
        try:
            await self.memory.upsert(session_id, text, "user", "utterance")
            
            result = await self.graph.run(session_id, text)
            
            aggregated = json.dumps(result)
            await self.memory.upsert(session_id, aggregated, "system", "final_response")
            await self.publish_event(session_id, "FINAL_RESPONSE", {"text": aggregated})
            
            return result
            
        except Exception as e:
            error_msg = f"Error processing user message: {str(e)}"
            await self.publish_event(session_id, "ERROR", {"error": error_msg})
            
            try:
                await self.memory.upsert(session_id, error_msg, "system", "error", metadata={"error": str(e)})
            except Exception:
                pass
                
            return {"error": error_msg}

    async def subscribe_session_queue(self, session_id: str):
        q = asyncio.Queue()
        self.session_queues.setdefault(session_id, []).append(q)
        return q

    async def unsubscribe_session_queue(self, session_id: str, queue):
        if session_id in self.session_queues and queue in self.session_queues[session_id]:
            self.session_queues[session_id].remove(queue)

    async def publish_event(self, session_id: str, event_type: str, data):
        queues = self.session_queues.get(session_id, [])
        for q in queues:
            try:
                await q.put({"type": event_type, "data": data})
            except Exception:
                pass