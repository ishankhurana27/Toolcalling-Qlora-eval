"""MCP demo: our own MCP server plus a client loop that lets the fine-tuned model drive it.

- `server.py`: a small MCP server with safe, offline tools (calculator, units, time, dates, notes).
- `agent.py`: MCP client loop. It lists the server's tools, renders them in the same prompt format
  the model was trained and evaluated on, parses `<tool_call>` blocks, calls the tools over MCP
  and feeds the results back until the model answers.
- `backends.py`: how text is generated (llama.cpp GGUF, an OpenAI-compatible completions
  server such as vLLM or llama-server, or a scripted backend for tests).
"""
