# Gemini Media MCP

<!-- mcp-name: io.github.CxOAGI/gemini-media-mcp -->

Plan, generate, compose, and edit images and video with Gemini image models, Veo 3.1, and Gemini Omni, with a cost estimate before every call and an optional Gemini 4 Carbon director that checks each take against your notes.

## What it does

- **Plan:** `plan_generation` ranks tool and model options for an intent with costs, and generates nothing.
- **Generate:** images with Gemini (Nano Banana 3 by default, up to 8K, with transparent backgrounds), video with Veo 3.1, fast video with Omni.
- **Compose:** storyboards, multi-beat reels, transitions between stills, bridges between clips.
- **Edit and extend:** masked image edits, image upscaling to 8K, splitting an image into layers, editable SVG, conversational video edits, seamless scene extension, loop and extend, and Omni upscaling on Vertex AI.
- **Direct:** optional `director_notes` have Gemini 4 Carbon turn your notes into checks, review each take, and retake on a clear fail.
- **Cost-aware:** any call runs `dry_run` for a quote; real runs report metered cost and its pricing source.

## Quick start

For **Claude Code**, use the [URL plugin installation](#claude-code-plugin).
For other local clients, use the shared setup wizard:

```bash
uv run gemini-media-mcp setup --client codex --write
```

**Release status:** Nano Banana 3 as the default image model and the
`upscale_image`, `decompose_image` and `generate_svg` tools arrive in
**0.1.16**. Until it is on PyPI, clone this repository and run these commands
from its root with `uv run`; after release, replace `uv run` with
`uvx --python 3.13`. Local client adapters and the Claude/Gemini plugins launch
`gemini-media-mcp==0.1.16`, so they cannot start until that release is on PyPI.

The wizard asks for Gemini API or Vertex AI, reuses configured credentials, masks
API-key entry, and defaults output to `~/gemini-media`. Vertex supports Application
Default Credentials (ADC) or a service-account file. Omni uses the selected
backend. A model-list request checks authentication without generating media;
generation permissions and quota still depend on the model and project.

Choose `claude-code`, `claude-desktop`, `codex`, `cursor`, `copilot`, `vscode`,
`gemini-cli`, or `cline`. For VS Code's current Copilot harness, choose `copilot`.
Config writes preserve unrelated settings and make a private backup (`.bak`,
then `.bak.1`, `.bak.2`, … on later runs; no backup is ever replaced);
previews redact secrets. Scripted setup requires `--write`, `--output PATH`, or
`--preview`; add `--output PATH` to older scripts that expected a paste-ready
configuration on stdout. See [client setup and troubleshooting](docs/clients.md).

```bash
# Gemini API: prompts for a hidden key, or reuses GEMINI_API_KEY
uv run gemini-media-mcp setup --client cursor --mode gemini --write

# Vertex: browser login once, then use your project
gcloud auth application-default login
uv run gemini-media-mcp setup --client codex --mode vertex --adc --project-id YOUR_PROJECT --write

# Check the current shell's server environment, without generating media
uv run gemini-media-mcp doctor
uv run gemini-media-mcp doctor --live
```

For **Gemini CLI**, a [URL-installable extension](docs/clients.md#gemini-cli-extension)
is also included. The wizard honors `GEMINI_CLI_HOME` when you use a separate
Gemini CLI profile. Directory metadata and release steps are in
[distribution and listings](docs/distribution.md).

## Claude Code plugin

Install this repository as a [Claude Code plugin marketplace](https://code.claude.com/docs/en/discover-plugins#add-a-marketplace).
The plugin runs the MCP server locally and exposes its image and video tools.
These instructions are validated with **Claude Code 2.1.325**; update Claude Code
if the configuration commands or form are unavailable.

We distribute the Claude Code plugin through **CxOAGI's GitHub marketplace**.
We are not submitting it to Anthropic's official catalog. See
[distribution eligibility](docs/distribution.md#anthropic-directory-eligibility).

### Install and configure

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and check
   that `uvx --version` works in the environment that starts Claude Code. `uvx`
   downloads Python 3.13 if needed and installs the server on its first launch.
2. Inside a Claude Code session, add the marketplace and install the plugin:

   ```text
   /plugin marketplace add https://github.com/CxOAGI/gemini-media-mcp
   /plugin install gemini-media@cxoagi
   ```

3. Choose **User** scope to make it available across your projects. For the
   simplest setup, fill in just **Gemini API key** and **Media output folder**
   (an absolute path, such as `/Users/you/gemini-media`). Leave the remaining
   options at their defaults. Get your key from [Google AI Studio](https://aistudio.google.com/apikey)
   and enter it in Claude's configuration form, not the chat.
4. Open `/mcp` and confirm the `gemini-media` plugin server is connected. If
   Claude asks for a reload, run `/reload-plugins` or start a new session.

Adding the marketplace makes the plugin appear in `/plugin` → **Discover**;
installing `gemini-media@cxoagi` is the next step. You do not need to clone this
repository or edit an MCP JSON file. The default setup provides Gemini images
and Omni video. For Veo or an existing Google Cloud project, use the Vertex
settings below.

<details>
<summary>Vertex AI and advanced configuration</summary>

| Option | Gemini API | Vertex AI |
|---|---|---|
| Media output folder | Absolute, writable path, e.g. `/Users/you/gemini-media` | Same |
| Gemini API key | Your key from [Google AI Studio](#gemini-api-setup) | On a fresh install, leave blank unless you also want Gemini API access for Omni |
| Use Vertex AI | Off | On |
| Google Cloud project | Leave blank | Your project ID |
| Vertex AI location | Keep `us-central1` | `us-central1` or your supported region |
| Vertex AI service account file | Leave blank | Absolute path to the JSON file, or blank for Application Default Credentials |
| Video GCS bucket | Leave blank | Optional `gs://your-bucket` |
| Omni backend | `auto` | `vertex` to keep Omni usage in your Vertex project |

Gemini API mode supports images and Omni video. Veo requires Vertex AI; follow
the [Vertex setup instructions](#vertex-ai-setup) for the Google-side setup.
The form has a shared set of fields for both modes, so leave the irrelevant
fields blank. An API key is required in Gemini API mode even though its field
is optional to allow Vertex-only installations.

</details>

Change settings at any time with:

```text
/plugin configure gemini-media@cxoagi
```

The API key is marked sensitive so Claude masks it and uses its credential
storage. An empty sensitive value does **not** clear a previously saved key.
To switch an existing Gemini installation to Vertex only, use the setup wizard:
`uv run gemini-media-mcp setup --client claude-code --mode vertex --adc --write`.
It clears saved credentials through Claude's native reinstall flow with
`--keep-data`, then verifies the selected configuration. See the
[scope and recovery details](docs/clients.md#preview-export-and-scripts).

The form's settings override the corresponding environment variables;
exporting `GEMINI_API_KEY` alone does not configure this plugin.
Other server options, such as `GCS_ALLOWED_BUCKETS` and `DIRECTOR_MODEL`,
can still be supplied in the environment that starts Claude Code. The plugin
clears inherited `GOOGLE_API_KEY` and `GOOGLE_SERVICE_ACCOUNT_JSON` so unrelated
shell credentials cannot override its configuration. For Vertex, configure a
service-account file or use ADC; the standalone server also supports inline JSON.

Use a media output folder outside Claude's plugin cache, and enter its full
absolute path rather than `~`. Images, videos, and manifests stay there across
plugin updates and removal. Local input files must be inside this folder too.
With `auto`, Omni prefers the Gemini API whenever an API key is configured,
including when **Use Vertex AI** is on; choose `vertex` to avoid that switch.

To check the tools without generating media, ask Claude:

> Use plan_generation to suggest an image generation plan. Do not generate anything.

Every generation tool also accepts `dry_run: true` for a free quote. Real
generation uses your Google account and incurs API charges.

### Install from a terminal

The equivalent shell commands are:

```bash
claude plugin marketplace add https://github.com/CxOAGI/gemini-media-mcp
claude plugin install gemini-media@cxoagi
```

The shell install does **not** prompt for credentials. Open a Claude session and
run `/plugin configure gemini-media@cxoagi` before using the server. For automated
configuration, Claude also supports `claude plugin configure gemini-media@cxoagi
--values-stdin`, which reads a JSON object with single-line string values. Use
the keys in [plugin.json](plugins/gemini-media/.claude-plugin/plugin.json), pass
boolean values as `"true"` or `"false"`, and supply secrets through stdin rather
than command arguments or committed files.

### Updates and troubleshooting

The plugin currently launches **`gemini-media-mcp==0.1.16`** through `uvx`. The
package version is pinned so an unrelated PyPI release does not silently change
the installed server. Plugin wrapper versions are separate from Python package
versions. To refresh the marketplace and install its latest plugin version:

```bash
claude plugin marketplace update cxoagi
claude plugin update gemini-media@cxoagi
```

Reload plugins when prompted, or start a new Claude session. Custom marketplaces
have automatic updates off by default; enable them in `/plugin` → Marketplaces
if desired. To remove the plugin, use `claude plugin uninstall gemini-media@cxoagi`.

- **`uvx` not found:** install uv and restart Claude from an environment whose
  `PATH` includes it. IDEs and GUI apps may have a different `PATH` from a terminal.
- **First launch is slow:** Python and dependency downloads need network access.
  Run `uvx --python 3.13 --from gemini-media-mcp==0.1.16 gemini-media-mcp --help`
  in a terminal to finish the downloads and see installation errors, then reconnect.
- **Missing credentials or a failed connection:** run `/plugin configure
  gemini-media@cxoagi`, check the mode and output path, and inspect `/mcp` for the
  server error. To configure the plugin with the source wizard, use
  `uv run gemini-media-mcp setup --client claude-code --write`.
- **Duplicate tools:** if you previously added this server manually with
  `claude mcp add`, remove that manual registration or disable the plugin.
- **Marketplace missing:** use the repository URL above, not the raw
  `marketplace.json` URL. This marketplace uses a plugin directory inside the
  cloned repository. Before these files are published, use the local developer
  installation below.

## Setup

### Prerequisites

- For images **and** video with the simplest setup: a Gemini API key ([setup instructions](#gemini-api-setup)). Video on the Gemini API runs on Gemini Omni (`generate_video_omni`); Google switched off Veo 3.1 there on **October 22, 2026**, and the Veo tools refuse on that backend and name the alternatives.
- For images and video with Veo, GCS output and Vertex-only features (e.g. controllable audio: `include_audio` maps to Veo's `generate_audio` config): a Google Cloud project with the Vertex AI API enabled and a service account with Vertex AI permissions ([setup instructions](#vertex-ai-setup))

### Environment Variables

For Vertex AI (images + video, GCS output, Vertex-only features):

```bash
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT=your-project-id
export GOOGLE_CLOUD_LOCATION=us-central1
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
```

**→ See [Vertex AI Setup](#vertex-ai-setup) for detailed instructions**

Alternatively, for the Gemini API (images, plus video through Gemini Omni; Veo needs Vertex AI):

```bash
export GEMINI_API_KEY=your-api-key
```

**→ See [Gemini API Setup](#gemini-api-setup) for detailed instructions**

Optional security hardening:

```bash
# Restrict gs:// fetches and output_gcs_uri to specific buckets.
# If unset and VIDEO_GCS_BUCKET is not set, gs:// fetches log a warning.
export GCS_ALLOWED_BUCKETS=bucket-a,bucket-b
```

Other variables the server reads:

| Variable | Description |
|---|---|
| `DATA_FOLDER` | Where generated media is written (default `data`). **Required** when running in a container |
| `VIDEO_GCS_BUCKET` | Default bucket for large video output; also seeds the `GCS_ALLOWED_BUCKETS` allowlist |
| `OMNI_BACKEND` | Which backend serves the omni tools: `auto` (default), `vertex`, or `gemini_api`. `auto` uses the Gemini Developer API whenever `GEMINI_API_KEY` is set — even on a Vertex server, which is a different project, billing path and quota pool. Set `vertex` to keep omni traffic in the Vertex project. A per-call `omni_backend` argument overrides it; every omni response reports `backend` and `backend_reason`. |
| `DIRECTOR_MODEL` | Model the [virtual director](#virtual-director) uses: `gemini-4-carbon` (default) or `gemini-3.8-flash`, about a third of the price. `gemini-4-argon`, which Google has deprecated, runs on Carbon with a warning |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | Service account key as inline JSON instead of a file path (Vertex mode only). Loaded into an in-memory credentials object; no temporary key file is created. `GOOGLE_APPLICATION_CREDENTIALS` also accepts inline JSON |
| `RUNNING_IN_CONTAINER` | Set to `true` by the Docker image. Makes `DATA_FOLDER` mandatory and switches the sse/streamable-http bind address to `0.0.0.0` (`127.0.0.1` otherwise). Presence of `/.dockerenv` has the same effect |
| `FASTMCP_HOST` | Bind address for the sse/streamable-http transports; `--host` wins over it |

### CLI flags

```bash
gemini-media-mcp [--log-level LEVEL] [--host HOST] [--port PORT] [--mount-path PATH] [stdio|sse|streamable-http]
```

- `--log-level`: `DEBUG`, `INFO` (default), `WARNING`, `ERROR`, `CRITICAL`
- `--host` / `--port`: bind address and port for `sse` / `streamable-http` (default port 8000)
- `--mount-path`: mount path for the `sse` transport (e.g. `/custom`). `streamable-http` ignores it and always serves `/mcp`.

`--host`, `--port` and `--mount-path` are also accepted *after* the transport subcommand, which is the only form a `docker run` entrypoint can produce. `--log-level` must come before it.

Local file:// and bare-path inputs are always restricted to `DATA_FOLDER`.
HTTP(S) fetches reject hosts that resolve to private, loopback, link-local,
or metadata IPs, and downloads are capped at 50 MB.

### Claude Desktop Configuration

From this checkout on macOS or Windows, configure Desktop Chat with:

```bash
uv run gemini-media-mcp setup --client claude-desktop --write
```

Quit and reopen Claude Desktop after setup. On other platforms, pass the actual
configuration file path with `--config-path`. Desktop configuration has automated
coverage; installation in Desktop Chat, the Desktop Code tab, and Cowork has not
been manually verified. The native plugin tests cover Claude Code's CLI on Linux.

For manual configuration, add to your Claude Desktop config
(`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS):

```json
{
  "mcpServers": {
    "gemini-media": {
      "command": "uvx",
      "args": ["gemini-media-mcp"],
      "env": {
        "GOOGLE_GENAI_USE_VERTEXAI": "true",
        "GOOGLE_CLOUD_PROJECT": "your-project-id",
        "GOOGLE_CLOUD_LOCATION": "us-central1",
        "GOOGLE_APPLICATION_CREDENTIALS": "/path/to/service-account.json"
      }
    }
  }
}
```

Or using Docker (note: `DATA_FOLDER` must be set to the host path, with matching volume mount):

```json
{
  "mcpServers": {
    "gemini-media": {
      "command": "docker",
      "args": [
        "run", "--rm", "-i",
        "-e", "GOOGLE_GENAI_USE_VERTEXAI=true",
        "-e", "GOOGLE_CLOUD_PROJECT=your-project-id",
        "-e", "GOOGLE_CLOUD_LOCATION=us-central1",
        "-e", "GOOGLE_APPLICATION_CREDENTIALS=/credentials.json",
        "-e", "DATA_FOLDER=/Users/yourusername/gemini-output",
        "-v", "/path/to/service-account.json:/credentials.json:ro",
        "-v", "/Users/yourusername/gemini-output:/Users/yourusername/gemini-output",
        "cxoagi/gemini-media-mcp"
      ]
    }
  }
}
```

This writes files to your host path and returns paths like `/Users/yourusername/gemini-output/images/abc.png` that Claude Desktop can open directly. The `DATA_FOLDER` directory will contain `images/` and `videos/` subdirectories.

## Available Tools

**Every generation tool supports `dry_run: true`** — it returns the cost estimate for the exact call that would run (rerouted model, snapped duration, bridges counted) and generates nothing. Real runs report the metered cost in the response and the sidecar manifest. `generate_clip` is the one to always price first: 3 beats at 8s is $2.40 on the fast tier and $9.60 on standard.


### Virtual director

`generate_image`, `generate_video` and `generate_video_omni` take optional `director_notes`: what the shot must get right, in plain words. Without them nothing changes: no extra call and no extra cost.

With notes, the tool:

1. Turns the notes into checks with Gemini 4 Carbon. Each check quotes the words of the notes it came from, and a check that quotes nothing in the notes is dropped as invented. Notes that cannot be checked by looking, such as file format or delivery, are listed under `skipped_notes`.
2. Renders the take exactly as it would without notes, then has Carbon review it against every check. The reviewer is also shown the images the render was given: always the image being edited and the first and last frames, and the first three of `image_uris` and of `reference_image_uris`. Each is named for what it is, and lists are numbered in your order, so in the notes "reference 1" is `reference_image_uris[0]` (on omni, `<IMAGE_REF_0>` works too) and "input image 1" is `image_uris[0]`. Each take lists what the reviewer was shown under `references_shown`; anything it was not shown is named in a warning, and a check that needs it comes back `unsure`. Each check comes back `pass`, `fail`, `unsure` or `not_applicable`, with where in the image or when in the clip the problem is. Clips are sampled at 4 frames a second. A fail that does not say where counts as `unsure`.
3. When a check fails and `max_retakes` allows (0 to 2, default 1), renders again with your prompt, unchanged, plus a "Director's notes for this take" list made from the failed checks' fix instructions, and reviews that take. The notes say they win wherever they conflict with your prompt. A check that particular text appears (a headline, a label) is a `text` check carrying the `literal` the notes asked for and, where the notes say it, a `target` such as "the smaller line under the headline". Its fix note is always `<Target> must read exactly: "<literal>"`, written by the server, because a model-written fix puts how to compare the text ("with no trailing period") after it and the next render prints that too; a target that is long, quotes anything, names the text itself or uses a comparison word falls back to "The text". How the text is compared stays in the check, which only the reviewer reads. A text check is not judged by the reviewer but transcribed by it: the reviewer copies out the text it sees, and the server compares that with the literal character for character, with runs of whitespace collapsed and curly quotes straightened; no transcription is `unsure`. Image models tend to add a trailing period to a short line, so write the literal the way the copy is actually set rather than against the model's habit.

It returns the first take that passes, or else the take with the fewest fails (on a clip, then the least time showing them), and says which. A retake can fix one check and break another, so it is never assumed to be better: every take is reviewed, and the take returned can be an earlier one. The top-level `prompt` is always the one you sent; when the returned take is a retake, `effective_prompt` is the text that rendered it. The response's `director` block lists the checks, every take with its prompt, media, verdict, per-check results and costs, `chosen_take`, and `retakes_used`. A retake that never rendered is listed too, with verdict `not_rendered`, its error and its prompt, so the fix notes can be read either way. Each omni take carries its own `interaction_id`, so a retake that was not returned can still be continued or reconciled. A take that returned several images (one per cutout) lists them all in `media_urls`, in order; the reviewer is shown every one, and `media_url` is the last. `review_attempts` counts the review requests; when it is 2, `retried_after` says why: `quota` (a 429, which is not billed), `transient` (a server error, which may be, and a warning says so) or `timeout` (which may be too). `cost` covers everything the call billed: every take and every director call. Each take's sidecar manifest records its review under `director_review`, together with your notes, the checks and the director model, so the manifest can be read without the response.

What holds throughout:

- **No confidence number.** The reviewer is never asked how sure it is, and none is reported. A model's own certainty is not calibrated; the states have to be compared with human labels before a number means anything.
- **A clip is judged second by second.** A check that must hold for the whole clip (steam throughout, no hands in frame) is a `throughout` check: the reviewer answers `y`, `n` or `?` for each second, and the server decides. Any `n` is a fail with the exact seconds as evidence; any `?`, or a list shorter than the clip, is `unsure`. A clip is judged in whole seconds, its length rounded to the nearest one (a 6.04 s clip is six seconds; an 8.6 s clip is nine, the last covering 8.0–8.6 s), so a gap shorter than a second fails that whole second.
- **The media cannot steer its own retake.** Text inside a render is assessed, never followed, and retake notes are built only from the fix instructions derived from your notes plus time ranges, never from what the reviewer wrote about the media.
- **The render always lands.** A review that hits a 429 or a server error is retried once after a short wait, if its time budget allows. A review that times out is sent once more with a fresh timeout, on the video tools only if it fits in what is left of `timeout_seconds` (`review_attempts`, `retried_after`, or `retry_skipped` when it would not fit); the request that timed out may still bill, and a warning says so. The call that turns notes into checks is also retried once after a timeout (`derive_attempts`, `derive_retried_after`); on the video tools only while at least half of `timeout_seconds` stays free for the render. A render the service turns away with a 429 or a server error is tried again after 10 s and then 30 s, or after the wait the 429 asked for, each time only when the time left fits the wait, a render and a review (`render_attempts`, `render_retried_after`, `render_retry_waits`; a retry that cannot fit says `reason: "budget"`). A render that was already submitted is never sent again. Image quotas can allow only a few renders a minute and recover over tens of seconds, so a retake is often refused seconds after the take before it. One that still cannot run (quota, timeout, a safety block, a clip over 14 MB inline) is recorded as `abstained` with a reason, and the take is still returned. An `unsure` review stops instead of paying for a retake.
- **No judgments about people.** Checks never assess a person's identity, likeness, age, sex or gender, race or ethnicity, health, emotion, attractiveness or body.

The kinds of thing a review catches: a line set in capitals when the notes asked for title case, a footer the prompt never mentioned, a size annotation printed on a label, hands entering the frame at 00:01–00:04, a clip with no steam for its first second.

On the video tools, `timeout_seconds` bounds the whole directed call, because MCP hosts cancel long calls and a cancelled call has already billed its renders. Each take renders in the time left; a review that could not finish is skipped (`abstained`, reason `deadline`), and a retake is not started when the previous take shows it would not fit. Raise `timeout_seconds`, and your host's limit, to leave room for retakes.

A `dry_run` with notes quotes the worst case: every take rendered and reviewed, each review at its output cap, no cache hits. Three charges cannot be priced in advance and are left out: an image render's input tokens (`generate_image` quotes output only), a director request that fails without reporting its usage, and a render that fails with a server error or a timeout and is tried again, which may bill for the failed attempt; a warning names either of the last two if it happens. A retake that fails is listed with `submission` saying how far it got: `submitted` (it may still bill, and its quote is counted where the tool gives one), `unknown` (it may have reached Google, so `cost` is a lower bound) or `none` (nothing billed). Inputs are validated by the tool's own dry run before the first director call is paid for, and checks derived for the same notes, prompt and model earlier in the server's life are reused rather than derived again; `checks_source` says `compiled`, `cache`, or `failed` when the notes could not be turned into checks, and a cached set adds no derive cost. Director calls use `gemini-4-carbon` ($4 / $20 per 1M input / output tokens); set `DIRECTOR_MODEL=gemini-3.8-flash` for about a third of that. On Vertex AI they go to the global endpoint, one of the three locations that serve Carbon. Google has deprecated `gemini-4-argon` and redirects it to Carbon from 2026-12-15; `DIRECTOR_MODEL=gemini-4-argon` already runs on Carbon, with a warning.

```json
{
  "prompt": "A ceramic mug on a walnut table, morning light",
  "model": "gemini-nano-banana-3",
  "director_notes": "The label reads GOLDEN HOUR in serif capitals. No people or hands in the shot. The handle faces right.",
  "max_retakes": 1
}
```

### plan_generation

**Start here when you are not sure which tool or model to use.** Describe what you want in plain language and get back ranked, ready-to-call plans — which tool, which model, which parameters, why that model won, what each option costs, and which models were ruled out and for what reason.

It generates nothing, costs nothing, and is instant: pure rule-based routing over this server's capability tables, not a model call. It never replaces the explicit `generate_*` tools — it tells you how to drive them.

**Parameters:**
- `intent` (required): plain language, e.g. `a 3-beat vertical reel about coffee`, `a poster with the words GRAND OPENING`
- Optional overrides (these always beat what's inferred from the text): `budget` (`cheap`/`balanced`/`best`), `media_kind`, `aspect_ratio`, `image_size`, `duration_seconds`, `num_beats`, `needs_text_rendering`, `needs_4k`, `needs_audio`, `needs_extension`, `num_reference_images`, `wants_gcs_output`, `is_draft`, `pinned_model`, `resolution` (exact video resolution, or an upscale's target), `source_video_uri` and `previous_interaction_id` (an existing clip or Omni interaction the plan edits, extends or upscales; carried into the routes' `params`)

**Returns:** ranked `routes` (tool, model, ready-to-use `params`, score, rationale, caveats, cost), `rejected` models **with reasons**, `conflicts`, a suggested multi-step `workflow`, and `notes`.

It catches requests that cannot work *before* you pay for the failure — 4K on a 1K-only model, Veo on the Gemini API, GCS output on the Gemini API — and reports each as a conflict with a fix.

An intent that asks for a new video and then an upscale is planned as two workflow steps: the render, then an `upscale_video_omni` call that takes its output. That covers `a 6 second video of a fox in snow, then upscale it to 4K`, a bare `..., then upscale`, and `... and upscale the result`; with no target named, the upscale is to 1080p. A 4K named in the render clause (`a 4K video of a dog, then upscale it`) is the upscale's target: the render is planned at 720p and the upscale at 4K. The render is always planned at a resolution the target takes: 720p for 4K, 360p for 720p, and for 1080p 360p on a cheap budget, else 720p. A render resolution you name that the target cannot take (360p, then upscale to 4K) leaves the render routes in the plan beside the `upscale_resolution` conflict, with no workflow and `is_satisfiable: false`. On Vertex AI the upscale step's rationale says the output comes back inline unless you add `output_gcs_uri` ([Large outputs on Vertex AI](#large-outputs-on-vertex-ai)). On the Gemini API, which has no standalone upscaling, the target resolution goes on the render instead. An intent to upscale a video you already have (`upscale my video to 4K`) plans the upscale alone.

A single shot of 11 to 15 seconds (`a 12 second video of waves on a beach`) is planned on `gemini-omni-1.2-flash`, which renders it in one call, and that route ranks first. Veo routes for it are `loop_extend` chains: an 8s `generate_video` render, then one ~7s extension, about 15s in all, as the route's caveat says. When a Veo chain ranks first (a pinned Veo model, a seed or negative prompt, or `budget="best"`), the workflow lists the 8s render and the extension as two steps. 9 or 10 seconds still snaps to Veo's 8s, with a caveat.

A transition between two frames is planned up to 10s, the longest any model interpolates between two endpoints. A longer one is the `transition_too_long` conflict, with no routes: extending a transition would carry the shot past its last frame, so ask for 10s or less and extend the result afterwards if you need more. With several beats (`num_beats`, or a brief that names them), `duration_seconds` is the whole reel's runtime and each beat gets its share; a share Veo cannot render snaps to its 4/6/8s ladder, and the caveat gives the total that results.

With a `previous_interaction_id`, the plan continues the interaction on the model this server recorded for it, set as `omni_model` in the route's `params`. With no record, `omni_model` is left out, so the tool continues on whichever model made the interaction. An extension asks for the seconds requested: `extend this by 6 seconds` is one 6s turn (`duration_seconds=6`), not the 10s default. A runtime total (`make this 20 seconds long`) is measured against the clip's recorded length, and the route's quote is priced from that length, as `extend_video_omni`'s own quote is. An interaction recorded on the retired `gemini-omni-1.1-flash` plans no routes: the `interaction_model_retired` conflict names the tool to pass the clip it saved to as `input_video_uri` instead (`generate_video_omni` for an edit, `extend_video_omni` for an extension, `upscale_video_omni` for an upscale). On Vertex AI, any Omni route whose output is large carries the [inline-delivery warning](#large-outputs-on-vertex-ai) as a caveat, unless `wants_gcs_output` is set. A route the tool would refuse is not planned: a recorded clip over 15s to edit or upscale, a clip already at the Gemini API's 30s extension ceiling, more than 6 reference images, or more than 2 images on a Vertex AI edit each come back as a conflict that says what to change. With 4 to 6 reference images only the Omni route is planned: Veo takes 3 and would send only the first 3.

An image brief is planned on `gemini-nano-banana-3` unless something in it points elsewhere: a cheap or draft brief goes to `gemini-3.1-flash-lite-image`, and legible text or `budget="best"` to `gemini-3-pro-image`. A poster counts as text when the brief names its words (`a poster that says SALE`, `a movie poster titled Night Train`, `with the headline ...`); `a poster of a cat` does not. Work that only Nano Banana 3 does is planned on it alone, with every other model listed under `rejected` and the reason: `8K`, a transparent background (`a game icon with a transparent background` plans `generate_image` with `background="transparent"`), an upscale of an existing image (`upscale_image`), splitting an image into layers (`decompose_image`) and an SVG (`generate_svg`). A brief that makes a new picture and then upscales or splits it (`a poster of a cat, then upscale it to 8K`, `a logo in editable layers`) is planned as two workflow steps: `generate_image`, then the tool that takes its output. Before an upscale the picture is rendered at 1K, or at 2K when the upscale is to 8K; before a layer split it is rendered at the size the brief asks for, up to 4K, the largest picture the server takes back as an input. The render's prompt is everything before the task, less the words that join the two (`then`, `and then`, `After that,`), so a description keeps its own commas and `and`. A brief about a picture you already have (`upscale my photo`, `I have a render of my kitchen and want to upscale it`) is planned as the tool alone. The planner reads this from the wording, so each plan says which reading it took and how to get the other: a note on the two-step plan, a caveat on the one-step route. Sentences after the task go into the render's prompt; words after it in the same sentence (`... to 4K with a transparent background`) are not in the prompt, and a note quotes them. A task the brief declines (`a poster of a cat, don't upscale it`) is not planned, and a note says so. `8K` is planned when it is asked for as a size (`in 8K`, `an 8K wallpaper`), and a note names the words it was read from. An `8k` among comma-separated quality tags (`sharp focus, 8k resolution, masterpiece`) or on a device (`shot on an 8K RED camera`) counts as wanting high resolution, which plans 2K, and a note says to set `image_size="8K"` if 8K was meant. Text in quotation marks is what the picture says, so `a poster with the text 'UPSCALE'` plans a poster, `an SVG icon with the word "video"` plans an SVG, not a clip, and `keep the text "8K"` names no upscale size. A layer count in the brief (`split the photo into 6 layers`) is planned as `layer_count` and quoted at that many layers. A task word that describes the subject (`an upscale restaurant`, `hair cut into layers`) plans no task, and a note says how it was read. When one brief names two of these tasks, the plan covers one and a note names the other. The deprecated `gemini-3.1-flash-image` is still offered, last, with a caveat saying so; pin it and it is the plan.

> Capability beats budget by design. Ask for legible text on a `cheap` budget and it still recommends `gemini-3-pro-image`: a cheap image that fails the brief isn't cheap.

### generate_storyboard

The missing step between an idea and `generate_clip`. Renders one keyframe per shot, then composes them into a **real, readable storyboard** — numbered panels with slug lines, prompts, camera notes and duration badges — instead of a bare list of image URLs.

Two artifacts come back, because MCP clients render inline images but do not execute HTML:
1. **A composited contact-sheet PNG** — written full-resolution to disk (`sheet_url`) and returned inline as a downscaled preview. The preview is the thing you look at in chat; open `sheet_url` when a panel needs a closer read. It is downscaled because the full board runs past a megabyte from about a dozen shots up, and an MCP client drops a result that large outright.
2. **A self-contained HTML page written to disk** (`file://` URL) with full-size frames, complete prompt text and cumulative timecode. Fully offline: images embedded as data URIs, no external requests.

**Parameters:**
- `shots` (required): ordered specs — `{prompt, caption?, duration_seconds?, notes?}`. `caption` is a slug line, `notes` are camera/lighting notes. Capped at **24 shots** per call, because every shot is a billed image
- `title`, `subtitle`: drawn on the board
- `model`, `aspect_ratio`, `image_size`: keyframe generation settings (`9:16` gives vertical panels)
- `theme`: `dark` (default) or `light`
- `dry_run`: price the whole board without generating

**A failed shot does not abort the board** — it renders as a clearly marked panel showing the actual error, so a partial storyboard stays reviewable, and it isn't billed. The `shots` list is designed to be fed straight into `generate_clip` as `beats` once the board reads well.

### generate_image

Generate and edit images using Gemini image models.

**Parameters:**
- `prompt` (required): Text description of the image
- `model` (required — there is no default; name one explicitly): Pick by use case.
  **GA (stable):**
  - `gemini-nano-banana-3` (Nano Banana 3) — the general-purpose choice and this server's default wherever one applies (`generate_storyboard`, `plan_generation`): 1K to 8K, up to 14 reference images, and the only model with transparent backgrounds and masked edits
  - `gemini-3-pro-image` (Nano Banana Pro) — reasoning and the most reliable text rendering, up to 4K, `thought_signature` for multi-turn editing
  - `gemini-3.1-flash-lite-image` — cheapest and fastest, but **1K output only**
  - `gemini-nano-banana-2.1` (Nano Banana 2.1) — Nano Banana 3's predecessor at the same price, up to 4K

  **Deprecated, still served:** `gemini-3.1-flash-image` (Nano Banana 2, the previous default). Google deprecated it on 2026-10-06 with no shutdown date and recommends `gemini-nano-banana-3`. A request for it runs on it, unchanged, and carries a notice under `warnings`. It bills twice what Nano Banana 3 does at 1K and 2K.

  | Per image | 1K | 2K | 4K | 8K |
  |---|---|---|---|---|
  | `gemini-nano-banana-3` | $0.0336 | $0.0504 | $0.1134 | $0.3402 |
  | `gemini-nano-banana-2.1` | $0.0336 | $0.0504 | $0.1134 | — |
  | `gemini-3.1-flash-lite-image` | $0.0336 | — | — | — |
  | `gemini-3.1-flash-image` | $0.0672 | $0.1008 | $0.1512 | — |
  | `gemini-3-pro-image` | $0.1344 | $0.1344 | $0.24 | — |

  These are the output image alone, as a `dry_run` quotes it. Input tokens and the model's reasoning are metered on top: a plain 1K render on Nano Banana 3 measured $0.038 and $0.041, and a masked edit $0.045, on 2026-12-08 and 09.

  > **Retired IDs are rerouted, not failed.** The models below no longer exist (or are about to). Requesting one still returns an image: the server substitutes the replacement Google published rather than letting the call 404. They are accepted only as compatibility aliases — request a GA model directly.
  >
  > | Retired ID | Gone since | Served by |
  > |---|---|---|
  > | `gemini-3-pro-image-preview` | 2026-06-25 | `gemini-3-pro-image` |
  > | `gemini-3.1-flash-image-preview` | 2026-06-25 | `gemini-nano-banana-3` |
  > | `imagen-3.0-generate-002` | 2025-11-10 | `gemini-nano-banana-3` |
  > | `imagen-3.0-capability-001`, `imagen-3.0-capability-002`, `imagen-3.0-fast-generate-001`, `imagen-3.0-generate-001`, `imagen-4.0-fast-generate-001`, `imagen-4.0-generate-001`, `imagen-4.0-ultra-generate-001` | 2026-08-17 | `gemini-nano-banana-3` |
  > | `gemini-2.5-flash-image` | 2027-03-15 (scheduled) | `gemini-3.1-flash-lite-image` |
  >
  > The replacements are the ones Google's deprecation table named on 2026-12-08. Two moved that day: Imagen Ultra used to reroute to `gemini-3-pro-image`, and the 3.1 Flash preview alias to `gemini-3.1-flash-image`; both now run on `gemini-nano-banana-3`, which bills less. `gemini-2.5-flash-image` is still served until 2027-03-15 (Google moved the date from 2026-10-02) and reroutes to the Lite model, which like it renders 1K only.
  >
  > Every substitution is announced on three channels so it cannot go unnoticed: a `warnings` entry in the response JSON, an MCP `warning`-level log notification to the client, and a `WARNING` record in the server log.
  >
  > If you hold Provisioned Throughput on a discontinued Imagen model, move that order yourself — Google does not stop it automatically at retirement.
- `image_uri`: Input image URI for image-to-image generation
- `image_base64`: Base64 encoded input image
- `reference_image_uris`: List of up to 14 reference image URIs for multi-image composition
  - Up to 6 object images for high-fidelity inclusion
  - Up to 5 human images for character consistency across scenes
- `image_size`: Output resolution (`1K`, `2K`, `4K`, `8K`) - must use uppercase K.
  `8K` is `gemini-nano-banana-3` only, and `gemini-3.1-flash-lite-image` supports `1K` only; asking a model for a size it
  cannot produce drops the parameter and returns a warning rather than failing the request.
  An 8K render is about 67 megapixels and takes minutes. It is larger than this server takes back as an input, so to edit or animate a picture, work at 4K or below and call `upscale_image` last. For the same reason `8K` cannot be combined with `director_notes`: the director could not open the take to review it, so the call is refused before anything is sent.
- `aspect_ratio`: Output aspect ratio (e.g. `1:1`, `16:9`, `9:16`)
- `background` (`gemini-nano-banana-3` only): `transparent` returns an RGBA PNG with a real alpha channel, `opaque` forces a filled background, `auto` (default) lets the model decide. Describe the subject only: naming a white, black or checkerboard background in the prompt paints it into the picture. Asking another model for `transparent` is refused before anything is sent, because it would return, and bill, an opaque image.
- `mask_uri` (`gemini-nano-banana-3` only): a PNG the same pixel size as `image_uri`, white where the edit may paint and black where the image stays. The prompt describes what goes in the white area. The image and mask are sent byte for byte, so the image must be a fully opaque PNG, JPEG or WEBP of 512x512 to 2048x2048 pixels in area and at most 8:1. That, and a mask that is not a PNG, is another size, or has no white pixel, is refused before anything is sent, as are the image, the mask and any references together over 20 MB on the Gemini API (100 MB on Vertex AI). The edit comes back the size of the image it edits and bills at that size, 1K up to 1024x1024 in area and 2K above: `image_size` `4K` or `8K` is refused beside a mask, and `1K`, `2K` and `aspect_ratio` are ignored. A dry run applies the same checks to whichever files are local or base64, and leaves a remote one to the render; with the image remote it quotes 2K, the most a masked edit can bill. With `director_notes`, the reviewer is shown the mask too. The result is a new encoding of the whole image, so the kept area matches the original closely but not bit for bit.
- `thinking_level`: `minimal`, `medium` or `high`. The Nano Banana models take all three and default to `medium`; the 3.1 Flash models take `minimal` and `high`; `gemini-3-pro-image` takes none. A level the model does not take is left out, with a warning. Higher is slower and bills more reasoning tokens.
- `media_resolution`: Input image processing quality (`MEDIA_RESOLUTION_LOW`, `MEDIA_RESOLUTION_MEDIUM`, `MEDIA_RESOLUTION_HIGH`)
- `person_generation`: Policy for generating people — `dont_allow`, `allow_adult`, or `allow_all` (some regions restrict these values)
- `thought_signature_url`: For multi-turn editing workflows — pass back the `thought_signature_url` from a previous response to continue editing the same image. (The parameter is the file URL; passing a `thought_signature` key is silently ignored by MCP.) Continue on the model that made it: a signature does not carry across models.
- `dry_run`: Return only the cost estimate and the resolved model/parameters — generates nothing, free and instant
- `director_notes`, `max_retakes`: Have the [virtual director](#virtual-director) check the image against your notes and retake on a fail

Every real run reports `usage` (the token counts the API metered) and `cost` derived from them, and writes both into the sidecar manifest. A dry run prices **the call that would actually be issued**: ask for `imagen-4.0-generate-001` at 4K and it quotes `gemini-nano-banana-3`; ask `gemini-3.1-flash-lite-image` for 4K and it quotes its 1K default and tells you why.

**What comes back.** `gemini-nano-banana-3` returns an opaque image as JPEG and a transparent one as PNG; the saved file's extension follows the bytes. When the model returns more than one image, every one is saved and billed, and the response lists them in order under `images` with a preview of each; `image_url` is the last. Previews show transparency as a grey checkerboard.

**Prompt-only work on `gemini-nano-banana-3`.** These need no parameter beyond the ones named:
- **Cutouts:** pass the photo as `image_uri` with `background="transparent"` and ask for the object: `Extract only the red espresso machine onto a transparent background, at its original position and scale.` Ask for several objects and each comes back as its own image.
- **Depth, surface-normal and segmentation maps:** pass the photo and describe the colour coding: `A metric depth map of this image, black at 0 m to white at infinity.` Maps come back as JPEG.

### upscale_image

Upscale 1 to 14 existing images to 2K, 4K or 8K on `gemini-nano-banana-3`. The picture is kept: same composition, same aspect ratio, more detail. There is no prompt.

**Parameters:**
- `image_uris` (required): the images to upscale, 1 to 14. They are sent byte for byte, not downscaled first as `generate_image`'s inputs are.
- `image_size`: `2K` (default), `4K` or `8K`
- `dry_run`: quote the call and send nothing

Checked before anything is sent, and by a dry run for local files: PNG, JPEG or WEBP (other formats are refused, not converted); each side 16 to 16,384 px, at most 8192x8192 px in all, an aspect ratio between 1:8 and 8:1; and for `8K` a 2K-tier input, more than about 2.1 megapixels (over about 1450x1450) or a long side of 4,096 px. To take a smaller image to 8K, upscale it to 2K first and upscale that result. One call carries at most 20 MB of images on the Gemini API, its documented limit for inline images, and 100 MB on Vertex AI; split a larger job into several calls.

One upscaled image comes back per input, in order, each with its `source_uri` and its own sidecar manifest. Every result comes back in one response, which holds 65,536 output tokens, so at most 5 images fit in one `8K` call; more is refused before anything is sent. Billing follows the size each image comes back at, capped at the size asked for: a 512x512 image upscaled with `4K` comes back 2048x2048 and bills at the 2K rate. Each image sent also bills 1,120 input tokens ($0.00168). A dry run quotes the size asked for plus those input tokens, the most each image can cost. Measured on 2026-12-08: a 1152x864 JPEG to `2K` came back 2304x1728 in 9 seconds for $0.0504.

### decompose_image

Split an image into 3 to 6 stacked layers on `gemini-nano-banana-3`. Layer 0 is the background with the foreground removed and painted in; each layer above it is one element alone on a transparent canvas the size of the whole image, where it was. Stack them back to front and the picture is rebuilt, so one element can be moved, restyled or swapped without touching the rest.

**Parameters:**
- `image_uri` or `image_base64` (one is required): the image to split
- `layers`: what each foreground layer holds, back to front: `["the torii gate", "the cat and the stone lantern", "the KYOTO title lettering"]`. 2 to 5 entries; the background is added. Naming the layers separates them far more cleanly than a count.
- `layer_count`: 3 to 6 layers in all, when `layers` is not given (default 4)
- `image_size`: size of every layer, `1K` (default) to `8K`. Layers come back at this size, not at the source's. Every layer comes back in one response, which holds 65,536 output tokens, so at most 5 layers fit at `8K`; 6 is refused before anything is sent.
- `aspect_ratio`: leave unset. The source's own shape is matched to the nearest ratio the model renders, which is what keeps the layers registered; a source more than 2% from all of them is reported under `warnings`.
- `thinking_level`: `high` for dense layouts and overlapping elements
- `dry_run`: quote the call and send nothing

Returns `layers` (each with `index`, `role`, `description`, `image_url`, size and a sidecar manifest), `composite_url` (the layers stacked back together, to compare with the source; left out, with a warning, when the layers are too large to stack, as 8K layers are), the `prompt` that was sent, `cost` and `usage`. The background comes back as JPEG and the foreground layers as PNG. **Every layer bills as an image**: three 1K layers measured $0.12 to $0.14 on 2026-12-08, and a dry run quotes the layers asked for. The call is slow: that same split took 35 seconds once and 167 seconds another time, so allow several minutes. The model does not always return the count asked for; a different count is reported under `warnings`.

Layers are raster images, so text in a layer is pixels. For editable text and shapes use `generate_svg`.

### generate_svg

Draw an editable, layered SVG on `gemini-nano-banana-3`: wording as live `<text>` elements and artwork in named `<g>` groups, in one file, with a flattened PNG preview beside it. Give an image as well to have it redrawn as vector artwork.

**Parameters:**
- `prompt` (required): what to draw, with any exact wording in quotes
- `image_uri` or `image_base64`: an image to redraw as vector artwork
- `aspect_ratio`, `image_size`: shape and canvas size. An SVG is drawn at `2K` when `image_size` is unset; `4K` and `8K` enlarge only the PNG preview, and raster layers inside the SVG are drawn at 2K at most.
- `thinking_level`: `minimal` is markedly faster and cheaper, and suits simple icons
- `dry_run`: quote the call and send nothing

Returns `svg_url` (the editable file), `image_url` (the PNG preview), `cost`, `usage` and a sidecar manifest beside the SVG.

- **Cost.** The PNG preview is free. What bills is each raster layer the model draws into the SVG, as an image at the size asked for up to 2K, and the markup and the model's reasoning, as text; a pure-vector SVG has no raster layer. Measured on 2026-12-08: a poster with one raster layer billed $0.13 in 53 seconds, and a flat icon redrawn from an image as paths at `thinking_level="minimal"` $0.07 in 27 seconds. None of that is known before the call, so a dry run quotes only the image sent to be redrawn ($0.00168, or nothing for a prompt alone), says so, and gives the price of one raster layer.
- **Fonts.** The text is usually set in a web font the SVG loads from `fonts.googleapis.com`. Offline, or in an editor that does not fetch, it falls back to another font. The response names every host the file loads from under `warnings`.
- **What is vector.** The wording is live text. The artwork in a group is often an embedded raster image, not vector paths, which makes the file large. Drawn from a prompt, an icon measured 1.2 MB and a poster 2.9 MB, and a logo whose two artwork layers came back as raster images, with no vector paths at all, 12.6 MB; an icon redrawn from an image came back as 9 KB of paths.
- **Opening it.** The file is written as the model returned it. If it contains a script, an event handler or a `<foreignObject>`, the response says so under `warnings`.

### generate_video

Generate videos using VEO models, which run on **Vertex AI** only. Vertex AI also provides GCS output and Vertex-only features such as `include_audio`. Google switched off Veo 3.1 on the Gemini Developer API on **October 22, 2026**; on a server using a Gemini API key this tool refuses before quoting anything and points to `generate_video_omni` (`gemini-omni-1.2-flash`, Google's named replacement) or Vertex AI.

**Parameters:**
- `prompt` (required): Text description of the video
- `model` (required — there is no default; name one explicitly):
  - `veo-3.1-generate-001`: Highest quality, 4/6/8s duration, audio support
  - `veo-3.1-fast-generate-001`: Faster generation with audio support
- `aspect_ratio`: `16:9` (default) or `9:16`
- `resolution`: Output resolution, `720p`, `1080p`, or `4K`
- `duration_seconds`: Video duration (4/6/8s), **default `8.0`** — the longest and most expensive option. Omitting it on `veo-3.1-generate-001` bills a full 8s render (from $3.20 at 720p/1080p); pass `4` explicitly when a short beat will do.
- `include_audio` (default `false`): Enable audio generation
- `person_generation`: Policy for generating people — `allow_adult` or `allow_all` (some regions restrict these values)
- `audio_prompt`: Audio description
- `negative_prompt`: Things to avoid in the video
- `seed`: Random seed for reproducibility
- `image_uri`: First frame image URI for image-to-video generation
- `timeout_seconds` (default `210`): Overall deadline for the render. Common MCP hosts cap one tool call at roughly four minutes; a render that outlives the *host's* limit is cancelled by the host — the caller sees a bare "Tool execution failed" with no message, cost or operation name, and the Veo operation completes and bills anyway (a 4K render did exactly this). Under the host ceiling the server answers first: a timeout returns a structured error naming the `generation_mode`, the `attempted_cost`, the `operation_name` to reconcile in the console, and `submission`: `submitted` (the render may still complete and bill), `unknown` (the submit call itself ran out of time, so it may have reached Google) or `none` (nothing was sent). Raise it if your host allows a longer call; 4K is the slowest tier.
- `draft` (default `false`): When `true`, routes the request to `gemini-omni-1.2-flash` for a fast 720p draft instead of Veo. Iterate fast, then re-run with `draft=false` to finalize on Veo. The draft runs as long as that Veo render will (4, 6 or 8 seconds), so a 3s request drafts at 4s, with a warning. At 720p Omni 1.2 is $0.069504/s; `draft_resolution="360p"` lowers that to $0.023172/s. See [Fast drafts vs. high-fidelity](#fast-drafts-vs-high-fidelity).
- `draft_resolution`: Resolution for a `draft=true` pass. Naming one renders the draft on `gemini-omni-1.2-flash`, the model that has a resolution parameter; `360p` is about a third of the 720p price and the cheapest render this server can issue. Unset uses Omni 1.2 at 720p. A draft has no Cloud Storage destination, so on Vertex AI a 1080p or 4K draft comes back inline with a warning ([Large outputs on Vertex AI](#large-outputs-on-vertex-ai)).
- `director_notes`, `max_retakes`: Have the [virtual director](#virtual-director) check the clip against your notes and retake on a fail

**Additional Parameters:**
- `last_frame_uri`: Last frame image URI for first+last frame control
  - When combined with `image_uri`, generates smooth transitions between frames
- `reference_image_uris`: List of up to 3 reference image URIs for subject preservation
  - Preserves the appearance of a person, character, or product in the output video
  - **Note**: Only supports 8-second duration (automatically enforced)
  - Cannot be used together with first/last frame inputs
- `extend_video_uri`: URI of existing VEO-generated video to extend
  - Extends the final second of the video and continues the action
  - Can be chained multiple times for longer videos (up to ~148s total)
  - Note: Cannot be used together with other image inputs

**Generation Modes** (automatically selected based on inputs):
- `text_to_video`: Text-only prompt
- `image_to_video`: First frame image input
- `first_last_frame`: First and last frame control
- `reference_to_video`: Reference images for subject preservation (8s only)
- `extend_video`: Extend existing video

### generate_video_omni

Generate video with **`gemini-omni-1.2-flash`**, the default for Omni, drafts and animatics. It is generally available on both the Gemini API and Vertex AI under the same model ID.

- `duration_seconds`: output length from **3 to 15** seconds, default 6, rounded to a whole second. Under 3 (including 0) renders 3s and over 15 renders 15s, with a warning on the real run; a dry run reports `requested_duration_seconds` beside the length it priced. A negative or non-finite value is refused, and so are the two combinations below that cannot render past 10s.
- `resolution`: `360p`, `720p` (default), `1080p`, or `4K`; the last two include upsampling. Left unset on a continuation of a `previous_interaction_id`, it is the resolution this server recorded for that clip, so an edit or extension of a 360p draft is sent and priced at 360p.
- `aspect_ratio`: `16:9` (default) or `9:16`.
- `first_frame_uri` / `last_frame_uri`: start/end keyframes. A last frame requires a first frame; interpolation renders **3–10s**, and a `last_frame_uri` with a longer `duration_seconds` is refused rather than shortened. Use the same image twice for a loop; it is sent once, with both roles naming it.
- `reference_image_uris`: up to **6** subject/style references, with explicit role bindings. `image_uris` remains available when the model should infer each image's role.
- `reference_video_uris`: up to **3** references of up to **3s** each for new generations. **Output over 10s takes at most 1 video reference**: 2 or 3 with a longer `duration_seconds` is refused. Reference audio is ignored; video references cannot accompany editing or extension.
- `input_video_uri`: edit an uploaded clip up to **15s** long. On Vertex AI, a `gs://` source is read by the service directly (a real run also downloads it once, up to 50 MB, to check its length; a dry run does not download it), and any other source is sent inline, up to 20 MB. On the Gemini API a clip too large to send inline is uploaded through the Files API. Editing an uploaded clip is not available in the European Economic Area (Google's restriction): the service refuses, and this server cannot check it first.
- `previous_interaction_id`: continue an existing conversation on its original model and backend. An edit (this or `input_video_uri`) sends no `duration_seconds` or `aspect_ratio`, so `requested_duration_seconds` is null: the service picks the length, the real run reports the measured one, and a dry run quotes an upper bound. A real run that cannot measure its output reports `duration_seconds: null` and the bound it billed as `duration_upper_bound_seconds`, so a later upscale or extension never reads the bound as the clip's length.
- `omni_model`: `gemini-omni-1.2-flash` unless set; naming the retired `gemini-omni-1.1-flash` runs on 1.2 (see [Retired: gemini-omni-1.1-flash](#retired-gemini-omni-11-flash)). Left unset with a `previous_interaction_id`, it is the model this server recorded for that interaction. Naming a model other than the recorded one is refused, since an interaction cannot change models; the error gives the two ways out (leave `omni_model` unset, or pass the saved video as `input_video_uri` to start a new interaction). `edit_video` and `extend_video_omni` follow the same rule.
- `omni_backend`: `auto`, `vertex`, or `gemini_api`. Auto prefers a configured Gemini API key; `OMNI_BACKEND=vertex` keeps requests on Vertex.
- `output_gcs_uri`: deliver to an allowed Cloud Storage bucket on Vertex; on the Gemini API it is ignored with a warning. Vertex AI treats the URI as a prefix and writes the video to a new object under it (`gs://bucket/clips/fox.mp4` gives `gs://bucket/clips/fox.mp4/<number>.mp4`), so pass a prefix ending in `/`; a URI ending in a file name gets a warning. The response's `video_url` names the object written, and the server downloads it once (up to the 50 MB fetch cap) to measure its length and resolution. A render above 720p, an extension turn, an edit (which can run 15s), or any other output over 10s can exceed the 4 MB inline response limit the Gemini API reference gives, so the Gemini API requests it as a Google-hosted URI rather than inline, and it is downloaded here automatically. See [Large outputs on Vertex AI](#large-outputs-on-vertex-ai) for what Vertex does without `output_gcs_uri`.
- `dry_run=true` validates and quotes without rendering; `timeout_seconds` (default 210) covers the whole interaction. A render still running when it runs out keeps rendering and bills: the error names its `interaction_id`, and [get_omni_interaction](#get_omni_interaction) collects it. google-genai sends a request refused with 408 or 429 again within a few seconds. One still refused with 429 started nothing, so it is sent again after the wait the refusal asks for (else 10s, then 20s), at most twice, and only while the deadline leaves a render's worth of time; the response warns when it was, and a failure reports `quota_retries`. A create that fails with a server error is never sent again, since the service may already have started the render and a second request would bill a second one (google-genai would resend it 4 times by default). A status check that fails with a 429, a server error or a dropped connection is read again, up to 3 times in a row.
- `director_notes`, `max_retakes`: have the [virtual director](#virtual-director) check the clip against your notes and retake on a fail. Each retake renders from your inputs again; it is not a conversational edit of the take before it.

Direct continuous camera movement, reference consistency, dialogue, speaker assignments, music and sound effects in the prompt. The model generates native synchronized audio. **Audio uploads, audio references and voice editing are unsupported by the current API**, even though launch demos show voice-conditioned examples.

Output-video pricing is $12 per million tokens: **$0.023172/s at 360p, $0.069504/s at 720p, $0.104256/s at 1080p, and $0.208512/s at 4K**. Quotes include one frame of encoder allowance; input and text tokens are additional when reported. See the [API guide](https://aistudio.google.com/docs/omni) and [pricing](https://aistudio.google.com/docs/pricing#gemini-omni-1.2-flash).

#### Retired: gemini-omni-1.1-flash

`gemini-omni-1.1-flash` is retired on this server. A call that names it, or Vertex AI's spelling `gemini-omni-1.1-flash-preview`, runs on `gemini-omni-1.2-flash` with 1.2's capabilities and pricing. Its response, dry run included, reports `requested_model` and carries a warning saying the call ran on 1.2. Google applies the same redirect to that ID from **December 3, 2026**; this server applies it now, so a client that hard-codes the ID keeps working. `plan_generation` never offers 1.1, and plans a `pinned_model` of 1.1 as 1.2 with a note saying why.

An interaction created on 1.1 cannot be continued, because an interaction cannot change models. `generate_video_omni`, `edit_video`, `extend_video_omni` and `upscale_video_omni` refuse a `previous_interaction_id` recorded on 1.1 before anything is fetched, quoted or billed, dry run included. The error names the clip that render saved (from its sidecar manifest, when one is recorded) and the call to make instead: pass the clip as `input_video_uri` to `extend_video_omni` or `upscale_video_omni`, or to `generate_video_omni` to edit it on 1.2.

The old `gemini-omni-flash-preview` endpoint was switched off October 22; requests to it are refused.

#### Large outputs on Vertex AI

The 4 MB inline response limit comes from the Gemini API reference, where a large render is delivered as a Google-hosted URI. Vertex AI has no such delivery: it writes the render to Cloud Storage when the request carries `output_gcs_uri`, and otherwise returns the video bytes in the response, for which its [upscaling page](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/video/upscale-videos) states no size limit. One policy covers `generate_video_omni`, `edit_video`, `extend_video_omni` and `upscale_video_omni`, and their dry runs:

- An output is large when it is 1080p or 4K, runs over 10s, is an edit (the service picks its length, up to 15s), is an extension turn (which returns the whole assembled clip), or is an upscale of a source over 10s or of unknown length (taken as 15s).
- On Vertex AI with no `output_gcs_uri`, a large output is rendered and returned inline. The dry run and the real response both carry a warning, given before anything renders, that `output_gcs_uri` is the safer delivery for an output that large.
- `extend_video_omni` sends `output_gcs_uri` with the final turn only, so with `times` above 1 the earlier turns come back inline, and a warning says so. To send every turn to Cloud Storage, extend one turn per call (`times=1`) with `output_gcs_uri`, continuing from the `interaction_id` each call returns.
- `generate_video(draft=true)` and `generate_clip(animatic=true)` render on Omni but have no Cloud Storage destination. A large draft or animatic beat on Vertex AI gets a warning that suggests a smaller output (720p or below, or 10s or shorter) or `generate_video_omni` with `output_gcs_uri` instead.
- If a render completes but its response carries no video, the error says so: the video was requested inline and no bytes came back. It gives the size as the likely reason when the output was large, and names `output_gcs_uri` as the way to have Vertex AI write the render to Cloud Storage. The interaction completed, so the render has been billed, and rendering it again bills again.

### edit_video

Refine the same clip across multiple turns: pass `previous_interaction_id` and a `prompt` describing a background/product swap, lighting or weather change, or a new aspect ratio. Omni 1.2 accepts source clips up to **15s**. `reference_image_uris` can guide edits: up to 6 on the Gemini API and 2 on Vertex. More is refused before anything is fetched or quoted. `resolution` selects the output tier and `output_gcs_uri` supports Vertex delivery. An edit can run 15s, so on Vertex AI without `output_gcs_uri` it comes back inline with a warning ([Large outputs on Vertex AI](#large-outputs-on-vertex-ai)).

The edit runs on the model and backend that created the conversation. Leave `omni_model` unset and it uses the model this server recorded for the interaction (1.2 when there is no record). Naming a different model is refused, since an interaction cannot change models. An interaction created on the retired `gemini-omni-1.1-flash` cannot be edited: the error names its saved clip, to pass as `input_video_uri` to `generate_video_omni` ([Retired: gemini-omni-1.1-flash](#retired-gemini-omni-11-flash)). `duration_seconds` and `aspect_ratio` remain accepted for compatibility and are omitted on edit requests; put framing changes in the prompt. Real results report measured duration when available; dry runs use the model's maximum as a labelled bound. Vertex interaction context is retained up to 7 days.

### extend_video_omni

Give exactly one `previous_interaction_id` or `input_video_uri`, plus a prompt that explicitly requests continuation. Omni uses the final **10s** of the source as context. `duration_seconds` selects a **3–10s** increment as a whole number of seconds (any other value is refused, not rounded); `times` chains turns up to a **30s total on the Gemini API**, at most 30 divided by the turn length per call (**3 turns** at the default 10s, 10 at 3s); continue from the returned `interaction_id` for more. Near the ceiling a turn appends the whole seconds that still fit (a 3.03s source's third 10s turn appends 6s, to 29.03s), and a turn with less than 3s left is not run. Vertex accepts inputs of any duration and retains up to their **last 30s** before appending each segment, so each output is at most **40s**. Reference images can introduce new elements; video references are unsupported for extension. Extending an uploaded clip is not available in the European Economic Area (Google's restriction): the service refuses, and this server cannot check it first.

Left unset, `duration_seconds` is not sent and the service appends its default 10s; set, it is sent on every turn. A `previous_interaction_id` turn cannot declare its task, so the service infers extension from the prompt. If it reads the turn as an edit, a set duration makes it refuse the turn before rendering, and the error says nothing was billed for that turn and to ask for the extension explicitly in the prompt before continuing from the same id. With no duration set, such a turn is rendered and billed as an edit.

Every turn renders the assembled clip, so each turn bills the footage from prior turns again. Use `dry_run=true` to inspect the estimate and `max_cost_usd` to cap the chain. The source's length prices each turn and trims the chain at the ceiling. It comes from this server's record of a `previous_interaction_id`, or from measuring an uploaded source: a local file on dry and real runs, anything else on a real run. A `gs://` source on Vertex is read by the service directly and downloaded once (up to 50 MB) only to measure it. A dry run does not download a remote source, so it prices an unmeasured one at an upper bound. Completed turns remain in the response if a later turn fails. The final `interaction_id` continues the chain. `resolution` works as in `generate_video_omni`, `output_gcs_uri` (Vertex) applies to the final turn, and `timeout_seconds` applies to each turn. Since a turn returns the whole clip so far, on Vertex AI each turn sent without `output_gcs_uri` (every turn but the last, when one is given) comes back inline with a warning ([Large outputs on Vertex AI](#large-outputs-on-vertex-ai)).

Left unset, `omni_model` continues a `previous_interaction_id` on the model this server recorded for it and extends an `input_video_uri` on 1.2. An interaction created on the retired `gemini-omni-1.1-flash` cannot be extended: the error names its saved clip, to pass here as `input_video_uri` ([Retired: gemini-omni-1.1-flash](#retired-gemini-omni-11-flash)).

### upscale_video_omni

Upscale an approved draft with Omni 1.2 on **Vertex AI** while preserving timing and audio. Provide exactly one `input_video_uri` or a Vertex `previous_interaction_id` from a 1.2 render, plus a target `resolution` (default `1080p`):

| Source | Supported targets |
| --- | --- |
| 360p | 720p, 1080p |
| 720p | 1080p, 4K |

Sources must be at most **15s**. The source's resolution and length come from this server's record of the interaction, or from measuring the file; a record without a resolution (a Cloud Storage take from an earlier build) is settled by measuring the clip it saved, on a real run. A local or HTTP source is sent inline, which Vertex caps at **20 MB**; a `gs://` source is read by the service directly, and a real run downloads it once (up to 50 MB) only to measure it. A dry run does not download a remote source, so supply `source_resolution` for one with no record, and for a source this server cannot download. A `source_resolution` that disagrees with the record or the measured dimensions is refused. `dry_run` quotes without rendering and `max_cost_usd` caps spend. A 360p → 4K conversion needs two calls through 720p; 1080p → 4K is unsupported.

A `previous_interaction_id` recorded on the retired `gemini-omni-1.1-flash` is refused, and the error names its saved clip to pass as `input_video_uri` ([Retired: gemini-omni-1.1-flash](#retired-gemini-omni-11-flash)).

An upscale interaction cannot be continued by id: the service refuses an upscale of one ("Exactly one input video is required for the upscale task"). Given one, `upscale_video_omni` and `extend_video_omni` send the clip it saved as `input_video_uri`, and `edit_video` edits that clip through `generate_video_omni`, at its recorded resolution; the response says so. When the clip is gone, the call is refused before anything is sent, naming it. So 360p → 4K is two calls by id: upscale to 720p, then upscale that interaction to 4K.

**`output_gcs_uri` is optional.** Every 1080p or 4K target, the default included, and a 720p target from a source longer than 10s or of unknown length (counted as 15s), can exceed the 4 MB inline response limit. Without `output_gcs_uri` the upscale is rendered and returned inline, which is how Vertex AI's upscaling page says it delivers when no Cloud Storage destination is given. The dry run and the real response carry a warning that `output_gcs_uri` is the safer delivery for an output that large; pass one to have Vertex AI write the upscale to Cloud Storage ([Large outputs on Vertex AI](#large-outputs-on-vertex-ai)).

Standalone upscaling bills zero input tokens. Output rates are 2,896 tokens/s for 360p → 720p or 720p → 1080p, 5,792 for 360p → 1080p, and 11,584 for 720p → 4K, at $12 per million tokens. See [standalone upscaling](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/video/upscale-videos). A quote prices the requested pair at the source's length (15s when unknown); a measured source is priced as measured, and a length that was not measured gets one frame of encoder allowance. `max_cost_usd` refuses a real run over the cap, and a dry run returns its quote with `would_be_refused`. A real run whose output comes back inline is metered at the length measured from the rendered file and at the resolution pair that actually rendered; if that pair has no published rate, the requested pair is priced and the cost detail says so. An output delivered to Cloud Storage is downloaded once (up to the 50 MB fetch cap) and measured the same way; one that cannot be read is priced as an estimate at the source's length, or 15s when that is unknown.

### get_omni_interaction

Check on an Omni render by its `interaction_id`, and save it once it has finished. For a render whose tool call ended first: a timeout, whose error names the `interaction_id`, or an MCP host that cut the call off. The service keeps rendering and bills it either way; this tool only reads, so it never bills.

- `interaction_id` (required): the id the timed-out call reported
- `omni_backend`: `gemini_api` or `vertex`, where the interaction was created, since an id resolves only there. Defaults to the backend this server recorded for it (a call that times out records it), else `OMNI_BACKEND`
- `wait_seconds`: how long to wait for a render still in progress, up to 1800 (default 0, one read). Many MCP hosts end a tool call near 240s

The response carries the service's `status`. While the render is in progress nothing is saved. Once it has completed, the video is saved (or, delivered to Cloud Storage, left there and downloaded once to measure), and the response carries `video_url`, the measured `duration_seconds` and `resolution`, and `cost` at those measurements. An upscale is priced at its recorded source resolution; an interaction this server has no record of is priced as a render. The interaction is recorded like any render, so `edit_video`, `extend_video_omni` and `upscale_video_omni` can continue from its id. One already saved is returned from its record without reading the service.

### loop_extend

Convenience wrapper that extends a Veo-generated video multiple times in one call. Each Veo extension adds ~7s, and can be chained up to 20 times. This is the **Veo** extension path; `extend_video_omni` is the Omni one, and they are not interchangeable.

**Parameters:**
- `video_uri` (required): The Veo-generated video to extend
- `prompt`: What the video continues with (default: "continue the action")
- `times`: Number of ~7s extensions to apply, 1-20 (default: 1)
- `model`: Veo model to use (default `veo-3.1-generate-001`)
- `aspect_ratio`: `16:9` (default) or `9:16` — must match the source video
- `include_audio`: Generate audio on the extended sections (default `true`)
- `output_gcs_uri`: GCS URI for output (required, or set `VIDEO_GCS_BUCKET`)

**Notes:**
- Veo 3.1 / Veo 3.1 Fast, on Vertex AI
- 720p

### generate_clip

Generate a **multi-beat short clip** — the building block for a reel or short. Each beat is rendered in order, and the tool returns an ordered manifest a cutting MCP (e.g. vfx-mcp) can splice into a finished clip.

This is the highest-leverage tool in the server: one call produces a whole sequence instead of N round-trips.

**Parameters:**
- `beats` (required): Ordered list of beat specs. Each accepts `{prompt, duration_seconds?, seed?, first_frame_uri?, negative_prompt?, audio_prompt?}`
- `aspect_ratio`: Default `9:16` for vertical social clips
- `model`: VEO model applied to every beat (default `veo-3.1-fast-generate-001`)
- `include_audio` (default `true`): Audio per Veo beat (Vertex only). An animatic's Omni audio has no switch, so passing it with `animatic` is ignored with a warning
- `beats` are capped at 20 per call — each is a billed Veo render, and `add_bridges` nearly doubles that. Split longer sequences into several clips
- `add_bridges`: Generate a transition between consecutive beats using the last frame of beat N and the first frame of beat N+1. Requires local (`file://`) beat outputs
- `animatic`: Render every beat with `gemini-omni-1.2-flash` (fast 720p) for a **storyboard preview of the whole reel** before committing to full Veo renders. Each beat runs as long as the Veo delivery will render it (4, 6 or 8 seconds), so a 3s beat previews at 4s, with a warning. With `add_bridges`, each bridge renders 4s on Omni 1.2 between the beats' frames, at the animatic's resolution, and is quoted and measured like a beat. Veo-only controls (`seed`, `negative_prompt`) are ignored in this mode
- `animatic_resolution`: Resolution for the animatic pass. Naming one renders it on `gemini-omni-1.2-flash`; `360p` is a third of the 720p price, which is what turns the preview from roughly the cost of the delivery render into a real saving on a long reel. An animatic has no Cloud Storage destination, so on Vertex AI a 1080p or 4K animatic, or a beat over 10s, comes back inline with a warning, given before any beat renders ([Large outputs on Vertex AI](#large-outputs-on-vertex-ai))
- `output_gcs_uri`: GCS URI for all outputs

**Partial failure is non-fatal.** A failed beat is recorded in the manifest's `errors` list and the run continues; bridges that would have used the failed beat are skipped.

**Returns:** a clip manifest — `{kind, aspect_ratio, segments[], total_duration_seconds, errors[]}`.

**Suggested flow:** run once with `animatic: true` to preview the whole sequence fast, then re-run with `animatic: false` once the beats read well.

### generate_transition

Generate a transition video **between two still frames** using Veo 3.1's first+last-frame mode. Pair with a cutting MCP that extracts the last frame of clip A and the first frame of clip B.

**Parameters:**
- `first_frame_uri` (required): Starting still (`gs://`, `https://`, `file://`)
- `last_frame_uri` (required): Ending still
- `prompt`: Transition motion and style (default: `smooth cinematic transition between the two frames`)
- `model`: Veo model — default `veo-3.1-fast-generate-001`
- `duration_seconds`: 4/6/8s, snapped to nearest
- `aspect_ratio`, `include_audio`, `audio_prompt`, `negative_prompt`, `seed`, `output_gcs_uri`

### generate_bridge

Same primitive as `generate_transition`, but takes **two clips instead of two stills**: it decodes the last frame of `from_clip_uri` and the first frame of `to_clip_uri` for you, so no frame extraction step is needed.

**Parameters:**
- `from_clip_uri` (required): Clip whose last frame starts the bridge
- `to_clip_uri` (required): Clip whose first frame ends the bridge
- `prompt`: Transition motion and style (default: `smooth cinematic cut between the two clips`)
- `model`, `duration_seconds`, `aspect_ratio`, `include_audio`, `audio_prompt`, `negative_prompt`, `seed`, `output_gcs_uri` — as above

**Returns:** JSON with `video_url`, `sidecar_url`, and the source clip URIs.

### Fast drafts vs. high-fidelity

There are two video paths, and you choose based on where you are in the workflow:

- **`gemini-omni-flash-preview` (switched off)** — 720p, 24fps, conversational multi-turn editing. No seeds, no negative prompts, no first/last-frame control. **Switched off on 2026-10-22**; pinning `omni_model="gemini-omni-flash-preview"` is now refused before any quote or call. The draft and animatic paths no longer route here.
- **`gemini-omni-1.2-flash` (fast, and far more controllable)** — everything above plus 360p/1080p/4K output, first/last-frame interpolation, video references, native audio, scene extension and, on Vertex AI, standalone upscaling. Still no seeds and no negative prompts. The default for `generate_video_omni`, `extend_video_omni`, `draft` and `animatic`, and the only model `upscale_video_omni` runs. A continuation (`edit_video`, or any `previous_interaction_id`) stays on the model that created the interaction.
- **Veo 3.1 / Fast (high-fidelity, Vertex AI only)** — up to 1080p/4K, seeds for reproducibility, first/last-frame control, reference images, and extension. The path for final renders. Reached via `generate_video` (default) and `loop_extend`.

Typical workflows (`plan_generation` recommends these as ordered `workflow` steps, with both figures quoted):
- **cheap draft → finalize**: run `generate_video_omni(omni_model="gemini-omni-1.2-flash", resolution="360p")` for a preview at roughly a third of the 720p price, then re-run at `720p`/`1080p`/`4K` — or on Veo — once the shot is right. The equivalent shortcuts are `generate_video(draft=true, draft_resolution="360p")` and `generate_clip(animatic=true, animatic_resolution="360p")`.
- **draft → upscale** (Vertex AI): approve a 360p or 720p render, then pass it to `upscale_video_omni` for a 1080p copy (or 4K from 720p) that keeps its frames, timing and audio. The copy comes back inline unless you pass `output_gcs_uri`, the safer delivery for it. `plan_generation` plans this for an intent like `a 6 second video of a fox in snow, then upscale it to 4K`.
- **two stills → interpolation**: give `generate_video_omni` a `first_frame_uri` and a `last_frame_uri` on 1.2 and it renders the motion between them — the same job `generate_transition` does on Veo, and the planner now offers both. The same URI for both loops the clip.
- **draft → finalize**: run `generate_video(draft=true)` to preview quickly on omni, then re-run the same prompt with `draft=false` to render the final on Veo.
- **animatic → final**: run `generate_clip(animatic=true)` to render each beat via `gemini-omni-1.2-flash` as a fast storyboard preview of the whole reel, then re-run with `animatic=false` (the default) to commit to full Veo renders.

> **Note:** `generate_clip`'s new `animatic` parameter (default `false`) renders each beat through `gemini-omni-1.2-flash` instead of Veo, so you can preview an entire reel quickly before committing to full Veo renders (Omni 1.2 costs less per second than either Veo tier).

## Google Vertex AI and Gemini Access

### Vertex AI Setup

Vertex AI gives you images and video plus GCS output and Vertex-only features. If you only need images and video without those extras, the [Gemini API](#gemini-api-setup) is simpler to set up.


#### Step 1: Create a Google Cloud Project
1. Go to the [Google Cloud Console](https://console.cloud.google.com)
2. Click the project dropdown at the top of the page
3. Click **"New Project"**
4. Enter a project name and click **"Create"**
5. Note your **Project ID** (you'll need this later)

#### Step 2: Enable Vertex AI API
1. In the Cloud Console, go to **"APIs & Services" > "Library"** (or visit [API Library](https://console.cloud.google.com/apis/library))
2. Search for **"Vertex AI API"**
3. Click on **"Vertex AI API"** in the results
4. Click the **"Enable"** button
5. Wait for the API to be enabled (this may take a minute)

#### Step 3: Create a Service Account
1. Go to **"IAM & Admin" > "Service Accounts"** (or visit [Service Accounts](https://console.cloud.google.com/iam-admin/serviceaccounts))
2. Click **"Create Service Account"** at the top
3. Enter a name (e.g., "gemini-media-mcp") and description
4. Click **"Create and Continue"**
5. In the "Grant this service account access to project" section:
   - Click the **"Select a role"** dropdown
   - Search for **"Vertex AI User"**
   - Select **"Vertex AI User"** role
   - Click **"Continue"**
6. Click **"Done"** (you can skip the optional "Grant users access" section)

#### Step 4: Download Service Account Key
1. In the Service Accounts list, find the account you just created
2. Click the three dots (⋮) in the **"Actions"** column
3. Select **"Manage keys"**
4. Click **"Add Key" > "Create new key"**
5. Select **"JSON"** as the key type
6. Click **"Create"**
7. The JSON key file will automatically download to your computer
8. **Important**: Move this file to a secure location and note the path (e.g., `~/credentials/gemini-media-service-account.json`)
9. **Security Note**: Never commit this file to version control or share it publicly

#### Step 5: Update Configuration
Use the following values in your configuration:
- `GOOGLE_CLOUD_PROJECT`: Your Project ID from Step 1
- `GOOGLE_CLOUD_LOCATION`: `us-central1` (or your preferred region)
- `GOOGLE_APPLICATION_CREDENTIALS`: Full path to the JSON key file from Step 4

### Gemini API Setup

The simplest way to generate both images and video:

1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy your key (starts with `AIzaSy...`)
5. Set the environment variable: `export GEMINI_API_KEY=your-api-key`

**Note**: On the Gemini API, video runs on Gemini Omni. Google switched off Veo 3.1 there (all tiers, including Lite) on **October 22, 2026**, so Veo needs Vertex AI, which also adds GCS output and Vertex-only features such as controllable audio.


## Contributing

### Development Setup

```bash
uv sync
```

### Running Tests

```bash
uv run pytest
```

This is hermetic and free: the paid live tests below skip unless you opt in.

### Claude Code plugin development

The marketplace is [`.claude-plugin/marketplace.json`](.claude-plugin/marketplace.json).
Its plugin is self-contained under [`plugins/gemini-media/`](plugins/gemini-media/).
The plugin uses the pinned PyPI server; editing `src/` does not change the server
it launches. To test local server changes, use the normal development environment.

Validate both manifests from the repository root:

```bash
claude plugin validate --strict .
claude plugin validate --strict plugins/gemini-media
```

To test installation without changing your normal Claude settings, create a
temporary configuration directory (Bash example):

```bash
plugin_test_config=$(mktemp -d)
CLAUDE_CONFIG_DIR="$plugin_test_config" claude plugin marketplace add ./
CLAUDE_CONFIG_DIR="$plugin_test_config" claude plugin install gemini-media@cxoagi
CLAUDE_CONFIG_DIR="$plugin_test_config" claude plugin details gemini-media
```

Run the optional package smoke tests with:

```bash
CLAUDE_PLUGIN_SMOKE=1 uv run pytest -q tests/test_claude_plugin.py
```

They launch the plugin's exact command from a temporary working directory, with
dummy Gemini and Vertex credentials, and check MCP initialization, tool discovery,
and a free planning call. They download the pinned public package if needed but
never generate media or use your Google credentials. The plugin CI workflow also
validates the manifests and tests installation in an isolated Claude configuration.
When Claude Code is installed, the tests also exercise its native credential
store with a unique disposable plugin: switching to Vertex removes the saved
dummy key, a failed configuration disables the plugin, and retrying restores it.

For a server upgrade, first publish and verify the Python release, update the
`.mcp.json` package pin and both READMEs, and bump the plugin's `version` in
`plugin.json` so Claude detects the update. Keep the version in that manifest
only; the marketplace entry intentionally does not duplicate it. Re-run the
checks above before publishing the marketplace changes.

### Live tests

`tests/test_live_omni_1_2.py` checks, against the real API, the questions about `gemini-omni-1.2-flash` that only a real render can settle. Every test in it spends money, so each one skips unless its credentials are set **and** `OMNI_LIVE_SPEND=1`. L3 and L3b, the 4K ones, also need `OMNI_LIVE_EXPENSIVE=1`. Credentials alone never run a paid test.

Run from the repo root; `-s` prints the request each test sent and what it measured:

```bash
# Vertex AI: L1, L2, L4-L7, L9-L13 (Vertex)
GOOGLE_GENAI_USE_VERTEXAI=true GOOGLE_CLOUD_PROJECT=<project> \
OMNI_LIVE_SPEND=1 uv run pytest tests/test_live_omni_1_2.py -v -s

# Gemini API: L2, L4, L5, L7, L9-L13 (Gemini API)
GEMINI_API_KEY=<key> OMNI_LIVE_SPEND=1 \
uv run pytest tests/test_live_omni_1_2.py -v -s

# Both backends, plus L3 and L3b, and L8 with a bucket
GOOGLE_GENAI_USE_VERTEXAI=true GOOGLE_CLOUD_PROJECT=<project> \
GEMINI_API_KEY=<key> OMNI_LIVE_SPEND=1 OMNI_LIVE_EXPENSIVE=1 \
OMNI_LIVE_GCS_BUCKET=<bucket> \
uv run pytest tests/test_live_omni_1_2.py -v -s
```

Vertex credentials are whatever the server takes: Application Default Credentials (for example `GOOGLE_APPLICATION_CREDENTIALS`) or `GOOGLE_SERVICE_ACCOUNT_JSON`. `GOOGLE_API_KEY` works in place of `GEMINI_API_KEY`. Each test runs the real server in-process on a scratch `DATA_FOLDER`.

| Test | What it settles | Runs on | Cost, at the published 1.2 rates |
|---|---|---|---|
| L1 | Upscaling an interaction by `previous_interaction_id`: a 3s 360p render, then an upscale to 720p | Vertex AI | about $0.18 |
| L1b | Upscaling an upscale's interaction: the same, then that upscale to 1080p, sent the clip it saved | Vertex AI | about $0.28 |
| L2 | Whether an extension turn that continues an interaction honours `duration_seconds`: a 3s 360p render, then two 3s turns, which bill the assembled 6s and 9s | each backend that has credentials | about $0.42 per backend |
| L3 | Whether a large output arrives inline on Vertex AI with no `output_gcs_uri`: a 10s 720p render, then an upscale to 4K | Vertex AI, with `OMNI_LIVE_EXPENSIVE=1` | about $2.10 |
| L3b | The same for a fresh render, since one switch covers all four Omni tools: a 3s 4K render | Vertex AI, with `OMNI_LIVE_EXPENSIVE=1` | about $0.63 |
| L4 | A call naming `gemini-omni-1.1-flash` sends 1.2, reports 1.2, and says why: a 3s 360p render | the backend the server's Omni default picks | about $0.07 |
| L5 | Extending an uploaded clip (`input_video_uri`) by 3s: the turn measures the source plus 3s | each backend | about $0.21 per backend |
| L6 | Upscaling an uploaded file through `upscale_video_omni` | Vertex AI | about $0.18 |
| L7 | A 12s render in one call: URI delivery on the Gemini API, inline on Vertex AI | each backend | about $0.28 per backend |
| L8 | Delivery to `output_gcs_uri`, then an upscale read from that `gs://` object | Vertex AI, with `OMNI_LIVE_GCS_BUCKET` | about $0.18 |
| L9a, L9b | A first frame, and a first/last-frame pair: the render's ends must resemble the images given for them | each backend | about $0.07 each per backend |
| L9c | A loop: one image as first and last frame is sent once, and both ends of the render resemble it. If it fails, send the image twice again | each backend | about $0.07 per backend |
| L10a, L10b | Two reference images, and a 2s reference clip, bound to their roles | each backend | about $0.07 each per backend |
| L11a, L11b | A night edit of an interaction, and of an uploaded clip: no duration or aspect ratio sent, and the result is darker | each backend | about $0.14 each per backend (up to $0.42 if the service makes the edit 15s) |
| L12a, L12b | `generate_video(draft=true)` and `generate_clip(animatic=true)` render on 1.2; the animatic measures portrait at 9:16 | the backend the server's Omni default picks | about $0.07 each |
| L12c | An animatic with `add_bridges`: the bridge is a first/last-frame render on 1.2 between the beats' frames, measured like a beat | the backend the server's Omni default picks | about $0.28 |
| L13 | A render whose call times out after the create is collected with `get_omni_interaction`, with nothing created | each backend | about $0.07 per backend |

Everything, with both backends and a bucket: about $7.24. L5-L13 alone: about $3.16. L2 costs about $0.91 per backend instead if the service ignores the duration, since `max_cost_usd` checks the estimate, not the bill.

The module docstring says what each outcome means for the code. Two of them decide a constant in `src/omni.py`: if L2 fails on either backend because the duration was refused or ignored, set `OMNI_CONVERSATIONAL_EXTENSION_SENDS_DURATION = False`; if L3 or L3b fails with a delivery error, set `OMNI_REFUSE_LARGE_INLINE_ON_VERTEX = True`, and every Omni tool then refuses a large Vertex AI output without `output_gcs_uri` before rendering, dry run included.

### Code Quality

```bash
# Type checking
uv run basedpyright src/ tests/

# Linting and formatting
uv run ruff check src/ tests/
uv run ruff format src/ tests/

# Pre-commit hooks
uv run prek
```

### Building Docker Image

```bash
docker build -t gemini-media-mcp .

# With specific version
docker build --build-arg VERSION=1.0.0 -t gemini-media-mcp:1.0.0 .
```

## License

MIT

