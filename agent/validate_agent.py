import asyncio
import json
from typing import Dict, Any, List
from utils import call_openai_chat

def validate_agent_node(memory_client):
    """Validation agent that can verify information and validate results"""
    
    async def node(task_input, publish_event=None, session_id=None):
        content_to_validate = task_input.get("content", "")
        validation_criteria = task_input.get("criteria", "general")
        context = task_input.get("context", "")
        
        agent_context = await memory_client.get_context_for_agent(
            session_id, "ValidateAgent", f"Validating content against criteria: {validation_criteria}", k=3
        )
        
        shared_context = task_input.get("shared_context", {})
        previous_output = task_input.get("previous_output", {})
        
        print(f"      ValidateAgent context: {len(agent_context['relevant_memories'])} relevant memories, {len(agent_context['recent_conversation'])} recent messages")
        print(f"      Shared context keys: {list(shared_context.keys())}")
        if previous_output:
            print(f"      Previous output keys: {list(previous_output.keys())}")
        
        await memory_client.store_agent_context(
            session_id, "ValidateAgent", f"Starting validation against criteria: {validation_criteria}", 
            {"content_length": len(content_to_validate), "criteria": validation_criteria, "shared_context_keys": list(shared_context.keys())}, 
            {"previous_output_keys": list(previous_output.keys()) if previous_output else []}, 
            {"status": "starting"}
        )
        
        if publish_event:
            await publish_event(session_id, "AGENT_THOUGHT", {
                "agent": "ValidateAgent", 
                "text": f"Validating content against criteria: {validation_criteria}"
            })
        
        system_prompt = """You are a validation agent. Analyze the provided content and validate it based on the given criteria.
        
        Return a JSON response with:
        {
            "is_valid": boolean,
            "confidence": float (0.0-1.0),
            "issues": [list of issues found],
            "suggestions": [list of improvement suggestions],
            "summary": "brief validation summary"
        }"""
        
        user_prompt = f"""Content to validate:
{content_to_validate}

Validation criteria: {validation_criteria}
Context: {context}

Please validate this content and return the JSON response."""
        
        try:
            validation_result = await call_openai_chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=400
            )
            
            try:
                parsed_result = json.loads(validation_result)
            except json.JSONDecodeError:
                parsed_result = {
                    "is_valid": False,
                    "confidence": 0.0,
                    "issues": ["Failed to parse validation result"],
                    "suggestions": ["Check input format"],
                    "summary": "Validation failed due to parsing error"
                }
            
            validation_text = f"Validation result: {parsed_result.get('summary', '')} - Valid: {parsed_result.get('is_valid', False)}"
            await memory_client.upsert(
                session_id, 
                validation_text, 
                "validate_agent", 
                "validation_result",
                metadata={
                    "criteria": validation_criteria,
                    "result": parsed_result,
                    "content_length": len(content_to_validate)
                }
            )
            
            await memory_client.store_agent_context(
                session_id, "ValidateAgent", f"Completed validation against criteria: {validation_criteria}", 
                {"content_length": len(content_to_validate), "criteria": validation_criteria, "shared_context_keys": list(shared_context.keys())}, 
                {"validation_result": parsed_result, "is_valid": parsed_result.get('is_valid', False), "previous_output_keys": list(previous_output.keys()) if previous_output else []}, 
                {"status": "completed", "is_valid": parsed_result.get('is_valid', False)}
            )
            
            if publish_event:
                await publish_event(session_id, "TOOL_OUTPUT", {
                    "agent": "ValidateAgent",
                    "validation_result": parsed_result,
                    "criteria": validation_criteria
                })
            
            return {
                "validation_result": parsed_result,
                "content_validated": content_to_validate[:200] + "..." if len(content_to_validate) > 200 else content_to_validate
            }
            
        except Exception as e:
            error_result = {
                "is_valid": False,
                "confidence": 0.0,
                "issues": [f"Validation failed: {str(e)}"],
                "suggestions": ["Check system configuration"],
                "summary": f"Validation error: {str(e)}"
            }
            
            if publish_event:
                await publish_event(session_id, "ERROR", {
                    "agent": "ValidateAgent",
                    "error": str(e)
                })
            
            return {
                "validation_result": error_result,
                "error": str(e)
            }
    
    return node
