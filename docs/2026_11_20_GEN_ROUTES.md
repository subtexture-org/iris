# The /gen routes: video clips and other queued generation

Decided by goodlux, 2026-11-20: one address on Iris for rendering video clips, shaped
like the image route, and usable as the pattern for any later model whose jobs are slow
and queued.

Iris relays `/gen` to Arke. Arke keeps the table of servers and picks one. Neither of
them reads, wraps or changes a request or a response. The caller speaks the upstream
server's own API (for clips today, ComfyUI's HTTP API) and gets that server's own
answers back.

## Words

- A **kind** is one model reached through one API. Today there is one kind, `ltx`:
  LTX-2.5 video through ComfyUI.
- A **server** is one machine that serves a kind. `ltx` has `clxbox` (ComfyUI on
  port 8188) and, while the Salad group `comfy-ltx-c` runs, one server per Salad
  machine, named by its tailnet hostname (`ltx-<machine id>`).

## Routes (Iris, port 1215)

| Route | What it does |
|---|---|
| `GET /gen` | Every kind, and for each server: `up`, `running`, `pending`, `error`, `info` |
| `GET /gen/{kind}` | The same for one kind |
| `ANY /gen/{kind}/pick/{upstream path}` | Arke picks the answering server with the shortest queue, forwards the request, and names the server in the response header `X-Arke-Server` |
| `ANY /gen/{kind}/on/{server}/{upstream path}` | Forwards the request to that server |

`ANY` is GET, POST, PUT or DELETE. The upstream path, the query string, the body and
its content type go through as sent. The upstream's status, body and content type come
back as given.

`GET /health` on Iris also carries a short form:
`"gen": {"ltx": {"available": true, "servers_up": ["clxbox"]}}`.

## One clip, start to finish

A job lives on one server, because the uploaded start image and the finished file are
on that server's disk. So the first request of a job uses `pick`, and every later
request of that job uses `on/<the server pick named>`.

```
# 1. Upload the start image. Arke picks the server.
curl -i -F image=@start.png -F overwrite=true http://127.0.0.1:1215/gen/ltx/pick/upload/image
#    → ComfyUI's answer, plus the header  X-Arke-Server: clxbox

# 2. Queue the workflow on that server. The body is ComfyUI's own /prompt body.
curl -X POST -H 'content-type: application/json' -d @workflow.json \
     http://127.0.0.1:1215/gen/ltx/on/clxbox/prompt
#    → {"prompt_id": "...", "number": ..., "node_errors": {}}

# 3. Ask until the job is in the history.
curl http://127.0.0.1:1215/gen/ltx/on/clxbox/history/<prompt_id>

# 4. Fetch the file the history names.
curl -o clip.mp4 'http://127.0.0.1:1215/gen/ltx/on/clxbox/view?filename=<name>&subfolder=video&type=output'
```

A job with no upload starts at step 2 with `pick/prompt` instead.

Other ComfyUI paths work the same way: `queue`, `interrupt`, `system_stats`,
`object_info`.

## The table

`GET /gen/ltx`:

```json
{"api": "comfyui",
 "available": true,
 "servers": {
   "clxbox": {"url": "http://100.76.220.61:8188", "up": true, "running": 1, "pending": 0,
              "error": null, "info": {"max_seconds": 15, "paid": false},
              "checked_age_s": 4.2}}}
```

- `up` is the result of the last probe (`GET /queue`, every 15 seconds).
- `running` and `pending` are the lengths of ComfyUI's own queue lists at that probe.
- `info` is whatever the operator wrote in Arke's config for that server, passed on
  as written. Arke does not enforce it. A caller that must not send a 15-second clip
  to a server whose `max_seconds` is 12 chooses the server itself and uses `on`.
- `available` is true when at least one server is up.

## When video is not available

clxbox has one graphics card. It runs either Forge (images, port 7860) or ComfyUI
(clips, port 8188). While it runs Forge and no Salad machine is up, `ltx` has no
server:

- `GET /gen/ltx` says `"available": false`.
- `pick` answers `503` with
  `{"origin": "arke", "reason": "backend_down", "scope": "fleet", "kind": "ltx", "servers": {...}}`.

The reverse case, images unavailable while clxbox runs ComfyUI, is reported by the
image route as before: Arke's `503` with `"reason": "backend_down"`.

## Statuses that are not the upstream's

Each of these bodies carries `"origin"`, so a caller can tell them from ComfyUI's own.

| Status | From | Meaning |
|---|---|---|
| 404 | arke | unknown kind, or unknown server after `on/` |
| 404 | iris | `gen.url` is not set in `iris.yml` |
| 503 | arke | `reason: backend_down`. `pick`: no server of the kind answers. `on`: that server gave no HTTP response |
| 503 | iris | `reason: backend_down`. Arke itself did not answer |

Everything else, including ComfyUI's `400` for a workflow it rejects, is the
upstream's own answer.

Two things about ComfyUI worth knowing, since nothing here hides them:

- ComfyUI answers `GET /history/<id>` with `{}` both for a job that has not finished
  and for an id it has never heard of. After a server restart, a job that was queued
  is gone and its id answers `{}` for ever. A caller needs its own time limit.
- A finished clip stays on the server's disk until somebody deletes it.

## Adding a model

A new kind is a block in `~/.config/arke/arke.yml` and a restart of Arke
(`arke stop`, `arke start`). No code changes in Arke or Iris.

```yaml
gen:
  kinds:
    helios:                          # the name callers use in the route
      api: comfyui                   # which API the caller must speak; told to callers
      probe_path: /queue             # GET; a 200 means the server is up
      queue_fields:                  # optional: where that answer holds the queue
        running: queue_running       # (a list or a number), used to pick the
        pending: queue_pending       # least busy server
      servers:
        clxbox:
          url: http://100.76.220.61:8188
          info: {max_seconds: 10}
        salad:
          tailscale: {hostname_prefix: "helios-", port: 8000}
          auth_file: ~/.config/arke/comfy-api-auth
```

- A server that is not ComfyUI works too: set `probe_path` to any cheap GET it answers,
  and leave `queue_fields` out if it has no queue to report.
- A `tailscale` server stands for every online tailnet machine whose hostname starts
  with the prefix (or that carries `tag:`), so a provider swapping machines needs no
  edit.
- `auth_file` holds `user:password`; Arke sends it as HTTP Basic to that server.

What the half hour goes on: start the model's server on clxbox, add the block, restart
Arke, read `GET /gen/<kind>`, and send one job through `pick`. Moving it to Salad is
the `tailscale` server entry.

## Where the code is

| Part | File |
|---|---|
| Table, probe, pick, forward | `arke/src/arke/gen.py` |
| Arke routes | `arke/src/arke/server.py` (`/gen...`) |
| Iris relay and the `/health` field | `iris/src/iris/door.py` (`_gen`, `_gen_summary`) |
| Tests | `arke/tests/test_gen.py` |
