#!/usr/bin/env python3
"""Whether a registry already serves this version, so a job run again skips it.

    already_published.py URL

URL is the version's own page or file at the registry: 200 means it is there, 404
that it is not. Writes `already=true` or `already=false` to GITHUB_OUTPUT. A
registry that gives any other answer is asked again, and then it is an error: a
guess would either skip a release or upload it twice.
"""

import os
import sys
import time
import urllib.error
import urllib.request


TRIES = 5
PAUSE = 30


def status(url):
    request = urllib.request.Request(url, headers={"User-Agent": "release-ci"})
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            return answer.status
    except urllib.error.HTTPError as refused:
        return refused.code
    except OSError as why:
        return str(why)


def already(url, ask=status, wait=time.sleep):
    for left in reversed(range(TRIES)):
        said = ask(url)
        if said in (200, 404):
            return said == 200
        if left:
            wait(PAUSE)
    raise SystemExit(f"::error::{url} answers {said}; run this job again later")


def main(url):
    there = already(url)
    print(f"{url}: {'already published, nothing to do' if there else 'not published yet'}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"already={str(there).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
