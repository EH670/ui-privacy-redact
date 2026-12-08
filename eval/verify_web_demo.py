"""End-to-end Playwright verification for the offline Web WASM demo (web/index.html)."""

from __future__ import annotations

import argparse
import functools
import http.server
import socketserver
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

from synth.generate import launch_browser


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify offline Web WASM demo end-to-end.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    web_dir = Path(__file__).resolve().parent.parent / "web"
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web_dir))

    class QuietServer(socketserver.TCPServer):
        allow_reuse_address = True

    with QuietServer(("127.0.0.1", 0), handler) as httpd:
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()

        errors: list[str] = []
        with sync_playwright() as p:
            browser = launch_browser(p)
            page = browser.new_page(viewport={"width": 1280, "height": 840})
            page.on("pageerror", lambda err: errors.append(f"pageerror: {err}"))
            page.on("console", lambda msg: errors.append(f"console.error: {msg.text}") if msg.type == "error" else None)

            page.goto(f"http://127.0.0.1:{port}/index.html", wait_until="networkidle")
            page.set_input_files("#modelInput", str(args.model.resolve()))
            page.wait_for_function("() => document.getElementById('modelStatus').textContent.includes('Loaded')", timeout=30000)

            page.set_input_files("#imageInput", str(args.image.resolve()))
            page.wait_for_function("() => document.getElementById('perfBar').textContent.includes('region(s) detected')", timeout=30000)

            status = page.locator("#modelStatus").text_content()
            perf = page.locator("#perfBar").text_content()
            det_text = page.locator("#detList").text_content()
            canvas_w = page.evaluate("() => document.getElementById('previewCanvas').width")
            browser.close()

        httpd.shutdown()

    print("WEB_DEMO_STATUS:", status)
    print("WEB_DEMO_PERF:", perf)
    print("WEB_DEMO_DETS:", det_text)
    print("WEB_DEMO_CANVAS_W:", canvas_w)
    if errors:
        raise RuntimeError(f"Browser errors detected: {errors}")
    if canvas_w <= 0:
        raise RuntimeError("Canvas did not render output image.")
    print("WEB_DEMO_VERIFIED_OK")


if __name__ == "__main__":
    main()
