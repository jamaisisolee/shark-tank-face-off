"""Build poster v3: fill the HTML template with the charts, then print it to an A0 PDF with headless Chrome.

    uv run python scripts/plot_poster_v3.py     # charts (once, or after the data change)
    uv run python scripts/build_poster_v3.py    # figures/poster/v3/poster_v3.html -> figures/poster/poster_v3.pdf

The template is figures/poster/v3/poster_v3.template.html (git-ignored with the rest of figures/,
because the poster embeds TV frames). Charts are inlined so their text uses the page's IBM Plex Sans.
The build prints a fit report: how much of each column the content uses, and any overflow.
"""

import base64
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictions import ROOT  # noqa: E402

V3 = ROOT / "figures" / "poster" / "v3"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
TEAL, SAND = "#1F6E78", "#BCAE93"


def person(col: str, x: float) -> str:
    return (f'<circle cx="{x + 5}" cy="3.4" r="3.1" fill="{col}"/>'
            f'<path d="M{x} 13 a5 5.2 0 0 1 10 0 z" fill="{col}"/>')


def people(cols: str) -> str:
    c = {"T": TEAL, "S": SAND}
    return f'<svg viewBox="0 0 24 13">{person(c[cols[0]], 0)}{person(c[cols[1]], 13)}</svg>'


def game() -> str:
    votes = '<div class="votes"><span class="v-n">N</span><span class="v-h">H</span><span class="v-s">S</span><span class="v-x">−</span></div>'
    return "\n".join(f'<div class="face"><img src="../game_{i}.jpg" alt=""><span class="no">{i}</span>{votes}</div>'
                     for i in range(1, 7))


def build_html() -> Path:
    html = (V3 / "poster_v3.template.html").read_text()
    html = re.sub(r"<!--svg:(\w+)-->", lambda m: (V3 / f"{m.group(1)}.svg").read_text(), html)
    html = re.sub(r"<!--ppl:(\w\w)-->", lambda m: people(m.group(1)), html)
    html = html.replace("<!--game-->", game())
    out = V3 / "poster_v3.html"
    out.write_text(html)
    return out


class Chrome:
    """Headless Chrome driven over --remote-debugging-pipe (JSON messages, NUL-terminated; stdlib only).

    --print-to-pdf can print before the web fonts arrive, so we wait for document.fonts.ready ourselves."""

    def __init__(self) -> None:
        self.prof = tempfile.TemporaryDirectory()
        to_r, self.to_w = os.pipe()
        self.from_r, from_w = os.pipe()
        def fds():  # Chrome reads commands on fd 3 and writes replies on fd 4
            r = fcntl.fcntl(to_r, fcntl.F_DUPFD, 10)          # move clear of 3/4 first
            w = fcntl.fcntl(from_w, fcntl.F_DUPFD, 10)
            os.dup2(r, 3), os.dup2(w, 4)                       # dup2 copies are inheritable
        self.proc = subprocess.Popen([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                                      f"--user-data-dir={self.prof.name}", "--remote-debugging-pipe", "about:blank"],
                                     preexec_fn=fds, close_fds=False,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(to_r), os.close(from_w)
        self.buf, self.n, self.session = b"", 0, None

    def call(self, method: str, **params):
        self.n += 1
        msg = {"id": self.n, "method": method, "params": params}
        if self.session:
            msg["sessionId"] = self.session
        os.write(self.to_w, json.dumps(msg).encode() + b"\0")
        while True:
            while b"\0" not in self.buf:
                self.buf += os.read(self.from_r, 1 << 20)
            raw, self.buf = self.buf.split(b"\0", 1)
            reply = json.loads(raw)
            if reply.get("id") == self.n:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply["result"]

    def js(self, expr: str):
        return self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)["result"].get("value")

    def open(self, url: str) -> None:
        target = self.call("Target.createTarget", url="about:blank")["targetId"]
        self.session = self.call("Target.attachToTarget", targetId=target, flatten=True)["sessionId"]
        self.call("Emulation.setDeviceMetricsOverride", width=3179, height=4494, deviceScaleFactor=1, mobile=False)
        self.call("Page.navigate", url=url)
        for _ in range(600):
            if self.js("document.readyState") == "complete":
                break
            time.sleep(0.1)
        self.js("document.fonts.ready.then(() => new Promise(r => setTimeout(r, 800)))")

    def close(self) -> None:
        self.proc.kill()
        self.prof.cleanup()


def main() -> None:
    page = build_html()
    pdf = ROOT / "figures" / "poster" / "poster_v3.pdf"
    c = Chrome()
    try:
        c.open(page.as_uri())
        print(c.js("document.getElementById('fitreport') && document.getElementById('fitreport').textContent"))
        data = c.call("Page.printToPDF", preferCSSPageSize=True, printBackground=True,
                      marginTop=0, marginBottom=0, marginLeft=0, marginRight=0)["data"]
        pdf.write_bytes(base64.b64decode(data))
    finally:
        c.close()
    print("wrote", page.relative_to(ROOT), "and", pdf.relative_to(ROOT))


if __name__ == "__main__":
    main()
