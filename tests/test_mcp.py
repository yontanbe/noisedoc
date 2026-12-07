"""End to end: start the MCP server over stdio, list tools, call analyze_noise."""
import asyncio
import json
import os
import sys

import pytest

mcp = pytest.importorskip("mcp")

from noisedoc.audio import TARGET_SR, synth, write_wav  # noqa: E402


async def _roundtrip(wav_path: str):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ, PYTHONPATH=os.path.abspath("src"))
    params = StdioServerParameters(command=sys.executable, args=["-m", "noisedoc.mcp_server"], env=env)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            result = await session.call_tool("analyze_noise", {"path": wav_path, "speed": "20:60", "lang": "he"})
            return names, result


def _payload(result):
    if getattr(result, "structured_content", None):
        return result.structured_content
    if getattr(result, "structuredContent", None):
        return result.structuredContent
    return json.loads(result.content[0].text)


def test_mcp_server_roundtrip(tmp_path):
    wav = tmp_path / "bearing.wav"
    write_wav(wav, synth("wheel-bearing", speed_start=20, speed_end=60), TARGET_SR)
    names, result = asyncio.run(_roundtrip(str(wav)))
    assert {"analyze_noise", "analyze_noise_base64", "make_sample"} <= names
    data = _payload(result)
    if "result" in data and isinstance(data["result"], dict):
        data = data["result"]
    assert data["candidates"][0]["id"] == "wheel_bearing"
    assert "מיסב גלגל" in data["summary"]
    assert os.path.exists(data["spectrogram_png"])
