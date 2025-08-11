import asyncio
from utils import call_openai_chat

def summary_agent_node(memory_client):
    async def node(task_input, publish_event=None, session_id=None):
        context = await memory_client.get_context_for_agent(
            session_id, "SummaryAgent", "Summarizing collected information", k=5
        )
        
        print(f"      SummaryAgent context: {len(context['relevant_memories'])} relevant memories, {len(context['recent_conversation'])} recent messages")
        
        await memory_client.store_agent_context(
            session_id, "SummaryAgent", "Starting summary generation", 
            {"input_keys": list(task_input.keys())}, {}, {"status": "starting"}
        )
        
        pieces = []
        if "search_output" in task_input:
            pieces.append(task_input["search_output"])
        if "results" in task_input:
            for r in task_input["results"]:
                pieces.append(f"{r.get('title','')}\n{r.get('snippet','')}\n{r.get('link','') or ''}")
        
        shared_context = task_input.get("shared_context", {})
        if shared_context:
            pieces.append("--- Shared Execution Context ---")
            if "search_results" in shared_context:
                pieces.append(f"Search Results: {str(shared_context['search_results'])[:300]}...")
            if "browser_results" in shared_context:
                pieces.append(f"Browser Results: {str(shared_context['browser_results'])[:300]}...")
            if "validation_results" in shared_context:
                pieces.append(f"Validation Results: {str(shared_context['validation_results'])[:300]}...")
        
        if context['relevant_memories']:
            pieces.append("--- Previous Agent Work ---")
            for memory in context['relevant_memories'][:3]:
                pieces.append(f"Context: {memory.get('text', '')[:300]}...")
        
        if context['recent_conversation']:
            pieces.append("--- Recent Activity ---")
            for msg in context['recent_conversation'][-3:]:
                if msg.get('agent') != 'SummaryAgent':
                    pieces.append(f"{msg.get('agent', 'Unknown')}: {msg.get('text', '')[:200]}...")

        mem_hits = memory_client.query(session_id, " ".join(pieces[:2]), k=3)
        for m in mem_hits:
            pieces.append(m.get("text", ""))

        combined = "\n\n".join([p for p in pieces if p])[:4000]

        system_prompt = "You are a concise summarizer. Produce (1) a 3-5 sentence summary, (2) 2-4 practical next steps or action items, and (3) a short title. Return JSON like: {\"title\":\"...\",\"summary\":\"...\",\"next_steps\":[\"...\",\"...\"]}"
        user_prompt = f"Source material:\n{combined}"

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]

        try:
            resp_text = await call_openai_chat(messages, max_tokens=600)
        except Exception as e:
            resp_text = f'{{"title":"summary-error","summary":"Summary failed: {str(e)}","next_steps":[]}}'

        import json, re
        try:
            parsed = json.loads(resp_text)
        except Exception:
            m = re.search(r"(\{[\s\S]*\})", resp_text)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = {"title": "summary", "summary": resp_text[:1000], "next_steps": []}
            else:
                parsed = {"title": "summary", "summary": resp_text[:1000], "next_steps": []}

        summary_text = f"{parsed.get('title','')} - {parsed.get('summary','')}\nNext steps: {parsed.get('next_steps',[])}"
        await memory_client.upsert(session_id, summary_text, "summary_agent", "summary")
        
        await memory_client.store_agent_context(
            session_id, "SummaryAgent", "Completed summary generation", 
            {"input_keys": list(task_input.keys()), "shared_context_keys": list(shared_context.keys())}, 
            {"summary": parsed, "summary_length": len(summary_text), "previous_output_keys": list(shared_context.keys())}, 
            {"status": "completed", "summary_length": len(summary_text)}
        )

        if publish_event:
            await publish_event(session_id, "AGENT_THOUGHT", {"agent": "SummaryAgent", "summary": parsed})

        return {"summary": parsed}
    return node