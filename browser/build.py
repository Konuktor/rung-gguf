import base64
import html
import json
from pathlib import Path

d = Path(__file__).resolve().parent
r = d.parent
page = (d / "report.html").read_text()
blobs = {
    k: base64.b64encode((r / "examples" / v).read_bytes()).decode()
    for k, v in [("base", "rows-q4.gguf"), ("patch", "rows.rung")]
}
blobs.update(
    fzstd=(d / "fzstd.js").read_text(),
    decode=(d / "decode.js").read_text(),
    licenses=html.escape(
        "Qwen2.5-7B-Instruct from Qwen, GGUF by bartowski. Excerpt repackaged into two 32-row test fixtures and a delta.\n"
        + (r / "examples/APACHE-2.0.txt").read_text()
        + "\nfzstd 0.1.1\n"
        + (d / "LICENSE-fzstd").read_text()
    ),
    data=json.dumps(
        [
            json.loads((r / "results" / f"{k}.json").read_text())
            for k in ["q45", "s45", "s48"]
        ]
    ),
)
for k, v in blobs.items():
    page = page.replace("@@" + k + "@@", v)
(r / "docs").mkdir(exist_ok=True)
(r / "docs" / "index.html").write_text(page)
