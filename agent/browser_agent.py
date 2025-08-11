import asyncio
import json
import time
import requests
from typing import Dict, Any
from config import FIRECRAWL_API_KEY, FIRECRAWL_SCRAPE_URL

def _firecrawl_scrape(url: str, options: Dict[str, Any] = None):
    """Scrape a webpage using Firecrawl API"""
    if not FIRECRAWL_API_KEY:
        return {"error": "Firecrawl API key not configured"}
    
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {FIRECRAWL_API_KEY}"
    }
    
    scrape_url = FIRECRAWL_SCRAPE_URL
    
    payload = {
        "url": url,
        "screenshot": True,
        "extractMetadata": True,
        "waitFor": 2000,
        "formats": ["markdown"]
    }
    
    if options:
        payload.update(options)
    
    try:
        resp = requests.post(
            scrape_url,
            headers=headers,
            json=payload,
            timeout=30
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": f"Scraping failed: {str(e)}"}

def browser_agent_node(memory_client):
    """Browser agent that can navigate, scrape, and interact with web pages"""
    
    async def node(task_input, publish_event=None, session_id=None):
        action = task_input.get("action", "scrape")
        url = task_input.get("url", "")
        description = task_input.get("description", "")
        
        context = await memory_client.get_context_for_agent(
            session_id, "BrowserAgent", f"Browser action: {action} on {url}", k=3
        )
        
        shared_context = task_input.get("shared_context", {})
        previous_output = task_input.get("previous_output", {})
        
        print(f"      BrowserAgent context: {len(context['relevant_memories'])} relevant memories, {len(context['recent_conversation'])} recent messages")
        print(f"      Shared context keys: {list(shared_context.keys())}")
        if previous_output:
            print(f"      Previous output keys: {list(previous_output.keys())}")
        
        await memory_client.store_agent_context(
            session_id, "BrowserAgent", f"Browser action: {action} on {url}", 
            {"action": action, "url": url, "description": description, "shared_context_keys": list(shared_context.keys())}, 
            {"previous_output_keys": list(previous_output.keys()) if previous_output else []}, 
            {"status": "starting"}
        )
        
        if publish_event:
            await publish_event(session_id, "AGENT_THOUGHT", {
                "agent": "BrowserAgent", 
                "text": f"Executing browser action: {action} on {url}"
            })
        
        result = {}
        
        if action == "scrape" and url:
            loop = asyncio.get_event_loop()
            scrape_result = await loop.run_in_executor(
                None, 
                _firecrawl_scrape, 
                url
            )
            
            if "error" not in scrape_result:
                result = {
                    "action": "scrape",
                    "url": url,
                    "content": scrape_result.get("markdown", "")[:2000],
                    "screenshot": scrape_result.get("screenshot"),
                    "metadata": scrape_result.get("metadata", {}),
                    "timestamp": time.time(),
                    "status": "success"
                }
                
                content_text = f"Browser scrape of {url}: {result['content'][:500]}..."
                await memory_client.upsert(
                    session_id, 
                    content_text, 
                    "browser_agent", 
                    "webpage_content",
                    metadata={"url": url, "action": action, "result": result}
                )
                
                await memory_client.store_agent_context(
                    session_id, "BrowserAgent", f"Completed browser action: {action} on {url}", 
                    {"action": action, "url": url, "description": description}, 
                    {"content_length": len(result.get('content', '')), "status": "success"}, 
                    {"status": "completed", "content_length": len(result.get('content', ''))}
                )
                
                if publish_event:
                    await publish_event(session_id, "TOOL_OUTPUT", {
                        "agent": "BrowserAgent",
                        "action": action,
                        "url": url,
                        "result": result
                    })
            else:
                result = {"error": scrape_result["error"], "status": "failed"}
                
        elif action == "navigate":
            result = {
                "action": "navigate",
                "url": url,
                "status": "navigated",
                "timestamp": time.time()
            }
            
            if publish_event:
                await publish_event(session_id, "TOOL_OUTPUT", {
                    "agent": "BrowserAgent",
                    "action": action,
                    "url": url,
                    "result": result
                })
                
        else:
            result = {
                "error": f"Unknown browser action: {action}",
                "supported_actions": ["scrape", "navigate"],
                "status": "failed"
            }
        
        return result
    
    return node
