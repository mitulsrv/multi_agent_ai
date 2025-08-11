# Multi-Agent AI System with SSE

A sophisticated multi-agent AI orchestration system with real-time coordination, live agent feedback, and persistent memory.

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- MongoDB
- OpenAI API key
- Firecrawl API key (optional)

### Installation
```bash
# Clone and setup
git clone <repo>
cd multi_agent_ai
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp env.example .env
# Edit .env with your API keys

# Start MongoDB and run
uvicorn main:app --reload
```

## 📡 API Endpoints
- `POST /session/start` - Create session
- `POST /session/{id}/message` - Send message
- `GET /session/{id}/stream` - Real-time updates (SSE)
- `GET /session/{id}/history` - Conversation history

## 🤖 Agents
- **Planner**: Task orchestration
- **Search**: Web search via Firecrawl
- **Browser**: Web scraping & navigation
- **Summary**: Content summarization
- **Validate**: Information validation

## 🔧 Configuration
See `env.example` for all required environment variables.
