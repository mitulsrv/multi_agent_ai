import asyncio
import requests
from config import FIRECRAWL_API_KEY, FIRECRAWL_SEARCH_URL, MAX_SEARCH_RESULTS

def _firecrawl_search(query, k=5):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {FIRECRAWL_API_KEY}"
    } if FIRECRAWL_API_KEY else {}
    
    payload = {
        "query": query,
        "limit": k,
        "location": "",
        "tbs": "",
        "scrapeOptions": {
            "formats": ["markdown"]
        }
    }
    
    try:
        resp = requests.post(FIRECRAWL_SEARCH_URL, headers=headers, json=payload, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        
        print(f"      Raw Firecrawl response keys: {list(data.keys()) if data else 'None'}")
        if data and "results" in data:
            print(f"      Results count: {len(data['results'])}")
            if data["results"]:
                print(f"      First result keys: {list(data['results'][0].keys())}")
        
        return data.get("data", [])
    except Exception as e:
        print(f"      Firecrawl search error: {e}")
        return []

def search_agent_node(memory_client):
    async def node(task_input, publish_event=None, session_id=None):
        q = task_input.get("query", "")
        k = task_input.get("k", MAX_SEARCH_RESULTS)
        
        context = await memory_client.get_context_for_agent(
            session_id, "SearchAgent", f"Searching for: {q}", k=3
        )
        
        shared_context = task_input.get("shared_context", {})
        previous_output = task_input.get("previous_output", {})
        
        print(f"      SearchAgent context: {len(context['relevant_memories'])} relevant memories, {len(context['recent_conversation'])} recent messages")
        print(f"      Shared context keys: {list(shared_context.keys())}")
        if previous_output:
            print(f"      Previous output keys: {list(previous_output.keys())}")
        
        await memory_client.store_agent_context(
            session_id, "SearchAgent", f"Searching for: {q}", 
            {"query": q, "k": k, "shared_context_keys": list(shared_context.keys())}, 
            {"previous_output_keys": list(previous_output.keys()) if previous_output else []}, 
            {"status": "starting"}
        )

        results = []
        if FIRECRAWL_API_KEY:
            try:
                print(f"      Searching with Firecrawl: {q}")
                loop = asyncio.get_event_loop()
                results = await loop.run_in_executor(None, _firecrawl_search, q, k)
                
                print(f"      Firecrawl returned {len(results) if results else 0} results")
                
                if results:
                    for i, result in enumerate(results):
                        if "link" not in result:
                            result["link"] = result.get("url", result.get("href", ""))
                        if "title" not in result:
                            result["title"] = result.get("snippet", result.get("description", ""))[:100] if result.get("snippet") or result.get("description") else "No title"
                        if "snippet" not in result:
                            result["snippet"] = result.get("description", result.get("content", ""))[:400] if result.get("description") or result.get("content") else "No snippet"
                        result["source"] = "firecrawl"
                        print(f"        Result {i+1}: {result.get('title', 'No title')} - {result.get('link', 'No link')}")
                        
            except Exception as e:
                print(f"      Firecrawl search error: {e}")
                results = []
        else:
            print("      Firecrawl API key not configured, falling back to memory search")

        if not results:
            print(f"      Falling back to semantic memory search")
            memories = memory_client.query(session_id, q, k=k)
            print(f"      Memory search returned {len(memories)} results")
            
            results = []
            for i, m in enumerate(memories):
                results.append({
                    "title": m.get("metadata", {}).get("type", f"memory-{i}"),
                    "snippet": (m.get("text") or "")[:400],
                    "link": None,
                    "source": "memory"
                })
                print(f"        Memory {i+1}: {m.get('metadata', {}).get('type', 'unknown')}")

        tool_text = f"Search results for '{q}':\n" + "\n".join([f"- {r.get('title','')} — {r.get('snippet','')[:200]}" for r in results])
        await memory_client.upsert(session_id, tool_text, "search_agent", "tool_output", metadata={"query": q, "result_count": len(results)})
        
        await memory_client.store_agent_context(
            session_id, "SearchAgent", f"Completed search for: {q}", 
            {"query": q, "k": k}, {"results": results, "result_count": len(results)}, 
            {"status": "completed", "result_count": len(results)}
        )

        if publish_event:
            await publish_event(session_id, "TOOL_OUTPUT", {"agent": "SearchAgent", "query": q, "results": results})

        return {"search_output": tool_text, "results": results}

    return node