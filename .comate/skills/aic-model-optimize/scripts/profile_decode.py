"""Plan one GPU profile, or explicitly run it against an existing compatible local server."""
import argparse
import http.client
import json
from pathlib import Path


def post(port, path, body, timeout):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        if not 200 <= response.status < 300:
            raise ValueError(f"{path} returned HTTP {response.status}")
        return data
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_ids", type=Path, help="JSON array of synthetic token IDs")
    parser.add_argument("--output-dir", required=True, type=Path, help="new absolute path on the server")
    parser.add_argument("--new-tokens", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--port", type=int)
    parser.add_argument("--run", action="store_true", help="send /start_profile then /generate on loopback")
    opt = parser.parse_args()
    if opt.run and (opt.port is None or not 1 <= opt.port <= 65535):
        parser.error("--run requires a valid --port")
    if not opt.output_dir.is_absolute() or opt.output_dir.exists():
        parser.error("use a new absolute --output-dir")
    if min(opt.steps, opt.new_tokens, opt.timeout) < 1:
        parser.error("steps, token count and timeout must be positive")
    try:
        ids = json.loads(opt.input_ids.read_text())
        if not isinstance(ids, list) or not ids or any(type(v) is not int or v < 0 for v in ids):
            raise ValueError("expected a nonempty JSON array of nonnegative integer IDs")
        profile = dict(output_dir=str(opt.output_dir), activities=["GPU"],
                       profile_by_stage=True, num_steps=opt.steps)
        sampling = dict(temperature=0, top_p=1.0, sampling_seed=opt.seed,
                        max_new_tokens=opt.new_tokens, ignore_eos=True)
        print(json.dumps(dict(run=opt.run, prompt_tokens=len(ids), profile=profile, sampling=sampling)),
              flush=True)
        if not opt.run:
            return
        ack = post(opt.port, "/start_profile", profile, opt.timeout)
        if ack.lstrip().startswith(b"{"):
            status = json.loads(ack)
            if status.get("success") is False or status.get("error"):
                raise ValueError("server declined profiling, generation skipped")
        data = post(opt.port, "/generate", dict(input_ids=ids, sampling_params=sampling), opt.timeout)
        response = json.loads(data)
        if not isinstance(response, dict) or not isinstance(response.get("meta_info"), dict):
            raise ValueError("missing generation meta_info")
        meta = response["meta_info"]
        keys = ("prompt_tokens", "cached_tokens", "completion_tokens", "spec_accept_length")
        counts = {key: meta[key] for key in keys if type(meta.get(key)) in (int, float)}
        print(json.dumps(counts, allow_nan=False))
        if counts.get("prompt_tokens") != len(ids) or counts.get("completion_tokens") != opt.new_tokens:
            raise ValueError("missing or unexpected token counts, exclude this sample")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
