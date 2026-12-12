# Backend endpoints

- `GET /health` - checks the server is up (no AI call)
- `GET /llm/test` - tests AI (Groq LLM) reachability
- `POST /ask` - asks a question, returns the answer with page citations (`{"question": "...", "agent": false}`)
