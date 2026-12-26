"""Download Playwright browser archives over IPv4 curl to avoid Node.js CDN/IPv6 timeouts."""

import os
import pathlib
import re
import subprocess

PRIMARY_MIRROR = "https://playwright.download.prss.microsoft.com/dbazure/download/playwright"


def main() -> None:
    env = os.environ.copy()
    env.setdefault("PLAYWRIGHT_DOWNLOAD_HOST", PRIMARY_MIRROR)
    out = subprocess.check_output(
        ["playwright", "install", "chromium", "firefox", "webkit", "--dry-run"],
        text=True,
        env=env,
    )
    pairs = re.findall(r"Install location:\s+(\S+)\s+Download url:\s+(\S+)", out)
    if not pairs:
        raise RuntimeError(f"No browser download URLs found in dry-run output:\n{out}")

    for loc_str, url in pairs:
        loc = pathlib.Path(loc_str)
        loc.mkdir(parents=True, exist_ok=True)
        marker = loc / "INSTALLATION_COMPLETE"
        if marker.exists():
            continue
        zip_path = "/tmp/pw_browser.zip"
        print(f"Downloading {url} -> {loc}", flush=True)
        subprocess.run(
            ["curl", "-4", "-fL", "--connect-timeout", "20", "--max-time", "300", "--retry", "5", "-o", zip_path, url],
            check=True,
        )
        subprocess.run(["unzip", "-q", "-o", zip_path, "-d", str(loc)], check=True)
        os.remove(zip_path)
        marker.touch()


if __name__ == "__main__":
    main()
