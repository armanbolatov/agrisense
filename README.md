# AgriSense

Remote sensing analysis platform built on Sentinel-2 satellite data from Microsoft Planetary Computer.

## Features

- **Satellite Preview** — RGB imagery for any region
- **NDVI / NDWI / EVI** — Vegetation and water index computation
- **SAM Segmentation** — Interactive click-to-segment using Segment Anything Model
- **AI Chat** — Natural language interface with geocoding (type a place name to navigate)
- **MCP Server** — Claude Code integration via Model Context Protocol

## Quick Start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
git clone https://github.com/armanbolatov/agrisense.git
cd agrisense
uv sync              # install dependencies
./start.sh           # start with Ollama (default)
```

Open http://localhost:8000 in your browser.

SAM segmentation also needs the ViT-H weights (2.4 GB):

```bash
curl -L --create-dirs -o ~/.cache/torch/hub/checkpoints/sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

To put a public demo on a rented GPU, see [deploy/README.md](deploy/README.md).

### Chat Providers

```bash
./start.sh                                    # Ollama (qwen2.5:3b)
ANTHROPIC_API_KEY=sk-... ./start.sh anthropic  # Anthropic
OPENAI_API_KEY=sk-... ./start.sh openai        # OpenAI
```

Open http://localhost:8000 in your browser.

## Usage

1. Draw a rectangle on the map or type a region name in the chat (e.g. `taldykorgan`, `pavlodar`)
2. Click any analysis button: Satellite Preview, NDVI, or SAM Load Area
3. For SAM: after loading, click on the map to segment objects (green = include, red = exclude)
4. Ask the AI chat questions about the analysis results

## Architecture

```
server.py          FastAPI backend — routes, job system, chat, geocoding
satellite.py       Sentinel-2 data access via Planetary Computer
geo_utils.py       Coordinate transforms, raster-to-vector, PNG encoding
indices.py         NDVI, NDWI, EVI computation
sam_segmenter.py   SAM wrapper with georeferencing
mcp_server.py      MCP tools for Claude Code
static/            Frontend (Leaflet map, dark UI)
start.sh           Launch script with provider selection
```

## Environment Variables

| Variable | Description |
|---|---|
| `CHAT_PROVIDER` | `local`, `anthropic`, or `openai` |
| `LOCAL_LLM_URL` | OpenAI-compatible endpoint (default: `http://localhost:11434/v1`) |
| `LOCAL_LLM_MODEL` | Model name for local LLM (default: `llama3`) |
| `SAM_CHECKPOINT` | Path to SAM weights (default: `~/.cache/torch/hub/checkpoints/sam_vit_h_4b8939.pth`) |

## License

MIT
