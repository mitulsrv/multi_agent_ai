import hashlib
import time
from motor.motor_asyncio import AsyncIOMotorClient
import chromadb
from chromadb.utils import embedding_functions
from config import MONGO_URI, CHROMA_DB_DIR, OPENAI_API_KEY, EMBEDDING_MODEL

class MemoryClient:
    def __init__(self):
        self.mongo = AsyncIOMotorClient(MONGO_URI)
        self.db = self.mongo["multi_agent"]
        self.messages = self.db["messages"]
        self.sessions = self.db["sessions"]

        self.chroma_client = chromadb.Client(
            chromadb.config.Settings(persist_directory=CHROMA_DB_DIR)
        )

        if OPENAI_API_KEY:
            self.embed_fn = embedding_functions.OpenAIEmbeddingFunction(
                api_key=OPENAI_API_KEY,
                model_name=EMBEDDING_MODEL
            )
        else:
            from chromadb.utils import embedding_functions as _ef
            self.embed_fn = _ef.DefaultEmbeddingFunction()

        self.collection = self.chroma_client.get_or_create_collection(
            name="memories", embedding_function=self.embed_fn
        )

    async def create_session(self, session_id: str):
        now = time.time()
        await self.sessions.insert_one({"session_id": session_id, "created_at": now})

    async def upsert(self, session_id: str, text: str, agent: str, item_type: str, metadata: dict = None):
        if not session_id or not text or not agent or not item_type:
            raise ValueError("session_id, text, agent, and item_type are required")
            
        metadata = metadata or {}
        doc = {
            "session_id": session_id,
            "text": text,
            "agent": agent,
            "type": item_type,
            "metadata": metadata,
            "created_at": time.time()
        }
        
        try:
            await self.messages.insert_one(doc)
        except Exception as e:
            print(f"MongoDB insert error: {e}")
            
        try:
            key = hashlib.sha1(f"{session_id}:{agent}:{item_type}:{text}".encode()).hexdigest()
            self.collection.add(
                ids=[f"{session_id}-{key}"],
                documents=[text],
                metadatas=[{"session_id": session_id, "agent": agent, "type": item_type, **(metadata or {})}],
            )
        except Exception as e:
            print(f"ChromaDB add error: {e}")
            pass

    async def get_history(self, session_id: str):
        cursor = self.messages.find({"session_id": session_id}).sort("created_at", 1)
        docs = []
        async for d in cursor:
            d["_id"] = str(d["_id"])
            docs.append(d)
        return docs

    def query(self, session_id: str, query: str, k: int = 5):
        try:
            results = self.collection.query(
                query_texts=[query], n_results=k, where={"session_id": session_id}
            )
        except Exception:
            return []
        hits = []
        if results and len(results.get("documents", [])) > 0:
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            for doc, meta in zip(docs, metas):
                hits.append({"text": doc, "metadata": meta})
        return hits

    async def get_context_for_agent(self, session_id: str, agent_name: str, current_task: str, k: int = 5):
        """Get relevant context for an agent based on current task and previous work"""
        try:
            context_query = f"{current_task} {agent_name} context"
            relevant_memories = self.query(session_id, context_query, k=k)
            
            recent_history = await self.get_recent_history(session_id, limit=10)
            
            context = {
                "relevant_memories": relevant_memories,
                "recent_conversation": recent_history,
                "session_context": await self.get_session_summary(session_id)
            }
            
            return context
        except Exception as e:
            print(f"Error getting context for agent {agent_name}: {e}")
            return {"relevant_memories": [], "recent_conversation": [], "session_context": {}}

    async def get_recent_history(self, session_id: str, limit: int = 10):
        """Get recent conversation history for context"""
        try:
            cursor = self.messages.find({"session_id": session_id}).sort("created_at", -1).limit(limit)
            docs = []
            async for d in cursor:
                d["_id"] = str(d["_id"])
                docs.append(d)
            return docs[::-1]
        except Exception as e:
            print(f"Error getting recent history: {e}")
            return []

    async def get_session_summary(self, session_id: str):
        """Get a summary of the current session context"""
        try:
            cursor = self.messages.find({"session_id": session_id}).sort("created_at", 1)
            messages = []
            async for d in cursor:
                messages.append({
                    "agent": d.get("agent", "unknown"),
                    "type": d.get("type", "unknown"),
                    "text": d.get("text", "")[:200],
                    "timestamp": d.get("created_at", 0)
                })
            
            summary = {
                "total_messages": len(messages),
                "agents_involved": list(set([m["agent"] for m in messages if m["agent"] != "user"])),
                "message_types": list(set([m["type"] for m in messages])),
                "recent_activity": messages[-5:] if messages else []
            }
            
            return summary
        except Exception as e:
            print(f"Error getting session summary: {e}")
            return {}

    async def store_agent_context(self, session_id: str, agent_name: str, task_description: str, 
                                 input_data: dict, output_data: dict, metadata: dict = None):
        """Store context about what an agent is working on for other agents to access"""
        context_text = f"Agent {agent_name} working on: {task_description}"
        
        await self.upsert(
            session_id, 
            context_text, 
            agent_name, 
            "agent_context", 
            metadata={
                "task_description": task_description,
                "input_data": str(input_data)[:500],
                "output_data": str(output_data)[:500],
                "timestamp": time.time(),
                **(metadata or {})
            }
        )