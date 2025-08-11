import uuid
import asyncio
from fastapi import FastAPI, Request, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from memory import MemoryClient
from planner import Planner
from config import SSE_KEEPALIVE

app = FastAPI(title="Multi-Agent Backend (LLM + Firecrawl)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

memory = MemoryClient()
planner = Planner(memory)

@app.post("/session/start")
async def start_session():
    session_id = "sess-" + uuid.uuid4().hex[:8]
    await memory.create_session(session_id)
    return {"session_id": session_id}

@app.post("/session/{session_id}/message")
async def post_message(session_id: str, payload: dict, background_tasks: BackgroundTasks):
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
        
    text = payload.get("text")
    if not text:
        raise HTTPException(status_code=400, detail="`text` required")
        
    try:
        background_tasks.add_task(planner.handle_user_message, session_id, text)
        return {"status": "accepted", "session_id": session_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process message: {str(e)}")

@app.get("/session/{session_id}/history")
async def history(session_id: str):
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
        
    try:
        return await memory.get_history(session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve history: {str(e)}")

@app.get("/session/{session_id}/stream")
async def stream(request: Request, session_id: str):
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
        
    async def event_generator():
        try:
            queue = await planner.subscribe_session_queue(session_id)
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE)
                        yield {"event": event["type"], "data": event["data"]}
                    except asyncio.TimeoutError:
                        yield {"event": "KEEP_ALIVE", "data": ""}
            finally:
                await planner.unsubscribe_session_queue(session_id, queue)
        except Exception as e:
            yield {"event": "ERROR", "data": {"error": f"Stream setup failed: {str(e)}"}}
            
    return EventSourceResponse(event_generator())

@app.get("/health")
async def health():
    return {"status":"ok"}

@app.post("/test/browser")
async def test_browser(payload: dict):
    """Test endpoint for browser agent functionality"""
    from agent.browser_agent import browser_agent_node
    from memory import MemoryClient
    
    url = payload.get("url", "https://example.com")
    memory = MemoryClient()
    
    try:
        browser_node = browser_agent_node(memory)
        result = await browser_node({
            "action": "scrape",
            "url": url,
            "description": "Test scraping"
        }, session_id="test-session")
        
        return {
            "status": "success",
            "url": url,
            "result": result
        }
    except Exception as e:
        return {
            "status": "error",
            "url": url,
            "error": str(e)
        }