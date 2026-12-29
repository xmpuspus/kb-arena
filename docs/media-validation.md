# Canonical media validation

The December 29 recording shows the offline study replay. The historical
records below list the inputs for the other examples.

## The 2026-08-05 captures used the 0.10.0 release candidate

This block covers the own-documents recording and the benchmark visual. The hero recording lists
its own capture environment below.

- KB Arena 0.10.0 release candidate from the repository virtual environment
- VHS 0.11.0
- FFmpeg 8.1
- Node.js 25.2.1
- Google Chrome 150.0.7871.189

## The December replay shows two pilots and one missed article

Run `vhs docs/tapes/hero-demo.tape` from the project root. The recording uses
Python 3.12 and the saved rankings in `studies/2026-12/rankings.json.gz`.
After recording, run `gifsicle -O3 --colors 64 -b docs/demo-support.gif`.
The [0.12.0 release](https://github.com/xmpuspus/kb-arena/releases/tag/v0.12.0)
includes the resulting GIF.

- `docs/demo-support.gif` has 93 frames at 1280 by 720 pixels and runs for 15.64 seconds.
- SHA-256 is `dbeccb61389c878e87314924255c034db201db5ae28847b6c5c0b34911d1f69c`.
- At 4.5 seconds the screen shows both analyses of the pilot timeout.
- At 10.5 and 13.5 seconds the lists show the reference document for `wixqa-expert-036`.

The results come from the checkout. The tape runs both commands in the
[study guide](../studies/2026-12/README.md) without a network connection.

## Own-documents recording

- Asset: `docs/demo-own-docs.gif`
- Source: `docs/tapes/own-docs.tape`
- Duration: 26.24 seconds
- SHA-256: `9fa37e80a7e9286ee2326c7a3a98e57f6a8a3f95e2b35b33f0826fea219ee22a`
- Command: `vhs docs/tapes/own-docs.tape`
- Reviewed frames: 3.0, 12.0, 19.0, and 25.0 seconds

The tape uses a temporary directory, creates an `Operations Handbook` Markdown file, and runs the
real `init-corpus` and `ingest` commands. The final frame confirms one document and two sections.

## Historical benchmark visual

- Asset: `docs/benchmark-evidence.png`
- Source: `scripts/render_benchmark_evidence.mjs`
- Dimensions: 1200 by 675 pixels
- SHA-256: `aefc2c94c1400e6bc7e11ab94007dff3219910acebf76cde8cc30d104260b55a`
- Data source: `results/run_855aac4e/retriever_lab.json`

Regenerate the HTML with `node scripts/render_benchmark_evidence.mjs`, then capture it with a
1200 by 675 headless browser viewport. The full-resolution PNG was inspected after capture. Its six
rows and three metrics match the JSON to three decimal places, and the interpretation limit remains
visible at README size.

## The social preview preserves the earlier recording

`docs/social-preview.png` shows a keyless run from `docs/demo.gif`.

GitHub has no REST endpoint for the social preview. Upload it by hand:
Settings, then General, then Social preview, then Edit, then Upload an image.
Check the result by opening `https://opengraph.githubassets.com/1/xmpuspus/kb-arena`
in a browser. GitHub caches that image, so the new one does not appear at once.

To make a preview of the December replay, run this command.

```
ffmpeg -ss 4.5 -i docs/demo-support.gif -vf "crop=1280:640:0:0" -frames:v 1 docs/support-preview.png
```

## The MCP recording shows a live server, not a printed transcript

- Asset: `docs/demo-mcp.gif`
- Source: `docs/tapes/mcp.tape` driving `scripts/mcp_stdio_demo.py`
- Size: 219008 bytes, 1280x800, about 24 seconds
- SHA-256: `a0ebcbe7bf8421d23dc49844a78fa96e410f586fe7343600046cf1ce7007f466`
- Capture environment: the `mcp` extra in a virtualenv at `/tmp/mcp-demo`, vhs 0.11.0

The driver starts `python3 -m kb_arena.mcp.server` as a subprocess and speaks
newline-delimited JSON-RPC on its stdin and stdout. Every line on screen comes
from the running server.

Four frames read back at one every six seconds:

- Frame 1: the `(mcp-demo)` prompt and the typed annotation.
- Frame 2: `-> initialize` sent and the reply `kb-arena, protocol 2025-11-25`.
- Frame 3: `tools/list` naming all eight tools, then the `list_corpora` table.
- Frame 4: the `compare` answer with `significant True` and `comparable False`,
  and the reason that neither file carries a manifest.

Rebuild it with:

```
python3 -m venv /tmp/mcp-demo && /tmp/mcp-demo/bin/pip install -e '.[mcp]'
vhs docs/tapes/mcp.tape
```
