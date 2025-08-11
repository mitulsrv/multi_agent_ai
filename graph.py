import json
import re
import asyncio
from utils import call_openai_chat
from agent.search_agent import search_agent_node
from agent.summary_agent import summary_agent_node
from agent.browser_agent import browser_agent_node
from agent.validate_agent import validate_agent_node


def _safe_parse_json(s: str):
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"(\{[\s\S]*\})|(\[[\s\S]*\])", s)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
        return None

def build_graph(memory_client, publish_event_fn):
    async def run(session_id: str, input_text: str):
        system = "You are a planner agent. Given a user request, output a JSON array of tasks. Each task: {id, name (search|summary|validate|browser), description, tool (search|none|browser), priority (1-5)}. Return only valid JSON."
        user = f"User request: {input_text}\nReturn only JSON array of tasks."
        messages = [{"role":"system","content":system},{"role":"user","content":user}]

        await publish_event_fn(session_id, "AGENT_THOUGHT", {"agent":"Planner", "text":"Invoking planner LLM to create task list."})

        try:
            planner_resp = await call_openai_chat(messages)
        except Exception as e:
            planner_resp = None

        tasks = _safe_parse_json(planner_resp) if planner_resp else None

        if tasks is None:
            await publish_event_fn(session_id, "AGENT_THOUGHT", {"agent":"Planner","text":"Planner returned invalid JSON, retrying with stricter instruction."})
            messages = [{"role":"system","content":system + " IMPORTANT: Return ONLY valid JSON array."},{"role":"user","content":user}]
            try:
                planner_resp = await call_openai_chat(messages)
                tasks = _safe_parse_json(planner_resp)
            except Exception:
                tasks = None

        if tasks is None:
            tasks = [
                {"id":"t1","name":"search","description":f"Search web for: {input_text}","tool":"search","priority":1},
                {"id":"t2","name":"summary","description":"Summarize results","tool":"none","priority":2}
            ]

        await publish_event_fn(session_id, "TASK_UPDATE", {"agent":"Planner", "tasks": tasks})

        last_output = {}
        shared_context = {}
        print(f"Executing {len(tasks)} tasks for session {session_id}")
        
        for i, t in enumerate(tasks):
            print(f"  Task {i+1}: {t.get('name', 'unknown')} - {t.get('description', 'no description')}")
            print(f"    Tool: {t.get('tool', 'none')}")
            print(f"    Priority: {t.get('priority', 'unknown')}")
            
            name = t.get("name")
            tool = t.get("tool", "")
            
            try:
                if name == "search" or tool == "search":
                    search_node = search_agent_node(memory_client)
                    search_input = {
                        "query": t.get("description"),
                        "shared_context": shared_context,
                        "previous_output": last_output
                    }
                    last_output = await search_node(search_input, publish_event=publish_event_fn, session_id=session_id)
                    shared_context["search_results"] = last_output
                    
                elif name == "summary" or name == "summarize":
                    summary_node = summary_agent_node(memory_client)
                    summary_input = {
                        **last_output,
                        "shared_context": shared_context,
                        "task_description": t.get("description")
                    }
                    last_output = await summary_node(summary_input, publish_event=publish_event_fn, session_id=session_id)
                    shared_context["summary"] = last_output
                    
                elif name == "browser" or tool == "browser":
                    print(f"    Executing browser task...")
                    browser_node = browser_agent_node(memory_client)
                    
                    url = t.get("url", "")
                    print(f"      Direct URL from task: {url}")
                    
                    if not url or not url.startswith("http"):
                        print(f"      No direct URL, checking previous results...")
                        if last_output and "results" in last_output:
                            print(f"      Previous results found: {len(last_output['results'])} items")
                            for result in last_output.get("results", []):
                                if result.get("link") and result["link"].startswith("http"):
                                    url = result["link"]
                                    print(f"      Found URL in previous results: {url}")
                                    break
                        
                        if not url:
                            print(f"      Performing search to find URLs...")
                            search_node = search_agent_node(memory_client)
                            search_query = t.get("description", "") or "web search"
                            search_input = {
                                "query": search_query,
                                "shared_context": shared_context,
                                "previous_output": last_output
                            }
                            search_result = await search_node(search_input, publish_event=publish_event_fn, session_id=session_id)
                            
                            if search_result.get("results") and len(search_result["results"]) > 0:
                                print(f"      Search found {len(search_result['results'])} results")
                                for result in search_result["results"]:
                                    if result.get("link") and result["link"].startswith("http"):
                                        url = result["link"]
                                        print(f"      Found URL in search results: {url}")
                                        break
                    
                    if url:
                        print(f"Scraping URL: {url}")
                        await publish_event_fn(session_id, "AGENT_THOUGHT", {
                            "agent": "Planner", 
                            "text": f"Browser agent will scrape: {url}"
                        })
                        
                        browser_input = {
                            "action": "scrape",
                            "url": url,
                            "description": t.get("description"),
                            "shared_context": shared_context,
                            "previous_output": last_output
                        }
                        last_output = await browser_node(browser_input, publish_event=publish_event_fn, session_id=session_id)
                        print(f" Browser task completed: {last_output.get('status', 'unknown')}")
                        shared_context["browser_results"] = last_output
                    else:
                        print(f"No valid URL found")
                        last_output = {"error": "No valid URL found for browser action"}
                        await publish_event_fn(session_id, "ERROR", {
                            "agent": "Planner", 
                            "error": "Browser agent could not find a valid URL to scrape"
                        })
                        
                elif name == "validate" or tool == "validate":
                    validate_node = validate_agent_node(memory_client)
                    validate_input = {
                        "content": str(last_output),
                        "criteria": t.get("description", "general"),
                        "context": f"Task: {t.get('name')}",
                        "shared_context": shared_context,
                        "previous_output": last_output
                    }
                    last_output = await validate_node(validate_input, publish_event=publish_event_fn, session_id=session_id)
                    shared_context["validation_results"] = last_output
                    
                else:
                    note = f"Executed task {t.get('name')} (no-op) - {t.get('description')}"
                    await memory_client.upsert(session_id, note, "planner", "task_note", metadata={"task": t})
                    if publish_event_fn:
                        await publish_event_fn(session_id, "TASK_UPDATE", {"agent":"Planner", "task": t, "note": note})
                    last_output = {"note": note}
                    
            except Exception as e:
                error_msg = f"Task execution failed for {t.get('name')}: {str(e)}"
                await memory_client.upsert(session_id, error_msg, "planner", "task_error", metadata={"task": t, "error": str(e)})
                if publish_event_fn:
                    await publish_event_fn(session_id, "ERROR", {"agent": "Planner", "task": t, "error": str(e)})
                last_output = {"error": error_msg}

        final = {"tasks": tasks, "result": last_output}
        return final

    return type("GraphRunner", (), {"run": staticmethod(run)})