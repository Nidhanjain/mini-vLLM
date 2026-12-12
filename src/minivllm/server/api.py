"""Stretch goal: FastAPI server with streaming (SSE). Do not start before M6.

Plan: a background task runs the engine loop (engine.step() repeatedly); each request gets an
asyncio.Queue; the endpoint streams tokens from that queue as server-sent events and cancels the
request (freeing its blocks) if the client disconnects.
"""
