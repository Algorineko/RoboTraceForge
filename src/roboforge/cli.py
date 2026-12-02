"""Read-only provider discovery; no inference or credentials required."""
import argparse
import json
import urllib.request

BASE_URL = "https://api.qnaigc.com/v1"


def qwen_candidates(payload):
    return sorted(row["id"] for row in payload["data"]
                  if "qwen3.8" in row.get("id", "").lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["models"])
    parser.parse_args()
    # Fixed provider endpoint prevents accidentally forwarding keys to arbitrary hosts.
    with urllib.request.urlopen(BASE_URL + "/models", timeout=30) as response:
        print(json.dumps(qwen_candidates(json.load(response)), indent=2))


if __name__ == "__main__":
    main()
