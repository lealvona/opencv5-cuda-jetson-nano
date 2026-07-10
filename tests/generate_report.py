#!/usr/bin/env python3
"""
Generate a self-contained feature-parity report from YOUR OWN test run.

Reads the results the two parity tests produce (results.json + optional
dnn_result.json) and the artifact images alongside them, and writes one
standalone HTML file with your numbers and your camera frames embedded.

Nothing from the project authors is baked in — the report is built entirely
from the artifacts in --artifacts, which come from your hardware. Keep the
output local, or share it yourself; it is git-ignored by default.

  python3 generate_report.py --artifacts ./artifacts --out ./my-parity-report.html

Optional Pillow or OpenCV is used to downscale embedded images if present;
otherwise images are embedded at full size.
"""
import argparse, base64, glob, html, json, os


def encode_image(path, max_w=640):
    """Return a data: URI. Downscale with OpenCV or Pillow if available."""
    data = None
    try:
        import cv2  # noqa
        import numpy as np  # noqa
        im = cv2.imread(path)
        if im is not None:
            h, w = im.shape[:2]
            if w > max_w:
                im = cv2.resize(im, (max_w, int(h * max_w / w)))
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                data, mime = buf.tobytes(), "image/jpeg"
    except Exception:
        pass
    if data is None:
        try:
            from PIL import Image  # noqa
            import io
            im = Image.open(path).convert("RGB")
            if im.width > max_w:
                im = im.resize((max_w, int(im.height * max_w / im.width)))
            b = io.BytesIO(); im.save(b, "JPEG", quality=82)
            data, mime = b.getvalue(), "image/jpeg"
        except Exception:
            pass
    if data is None:  # last resort: embed raw
        with open(path, "rb") as f:
            data = f.read()
        mime = "image/png" if path.lower().endswith(".png") else "image/jpeg"
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())


CSS = """<style>
:root{--bg:#0e141a;--panel:#151d25;--panel2:#1b2530;--line:rgba(255,255,255,.09);
 --ink:#e2e9e6;--muted:#8b9a97;--faint:#5f6f6c;--accent:#ff7a33;--pass:#5cc07e;
 --gap:#d09a44;--dnn:#3fb9cd;--shadow:0 1px 0 rgba(255,255,255,.03),0 18px 40px rgba(0,0,0,.45);}
@media(prefers-color-scheme:light){:root{--bg:#f3f5f2;--panel:#fff;--panel2:#f6f8f5;
 --line:rgba(20,30,25,.12);--ink:#16201c;--muted:#5a6863;--faint:#889691;
 --shadow:0 1px 2px rgba(20,30,25,.06),0 18px 40px rgba(20,30,25,.10);}}
:root[data-theme=dark]{--bg:#0e141a;--panel:#151d25;--panel2:#1b2530;--line:rgba(255,255,255,.09);
 --ink:#e2e9e6;--muted:#8b9a97;--faint:#5f6f6c;--shadow:0 1px 0 rgba(255,255,255,.03),0 18px 40px rgba(0,0,0,.45);}
:root[data-theme=light]{--bg:#f3f5f2;--panel:#fff;--panel2:#f6f8f5;--line:rgba(20,30,25,.12);
 --ink:#16201c;--muted:#5a6863;--faint:#889691;--shadow:0 1px 2px rgba(20,30,25,.06),0 18px 40px rgba(20,30,25,.10);}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
 font:400 16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
.mono{font-family:ui-monospace,"Cascadia Code","SF Mono",Menlo,Consolas,monospace}
.wrap{max-width:1080px;margin:0 auto;padding:clamp(20px,5vw,56px) clamp(16px,4vw,32px)}
.eyebrow{font-family:ui-monospace,Consolas,monospace;font-size:12px;letter-spacing:.22em;
 text-transform:uppercase;color:var(--accent);margin:0 0 14px}
h1{font-size:clamp(28px,5vw,44px);line-height:1.06;letter-spacing:-.02em;font-weight:800;margin:0 0 16px;text-wrap:balance;max-width:18ch}
h1 em{font-style:normal;color:var(--accent)}
.lede{font-size:clamp(16px,2vw,19px);color:var(--muted);max-width:62ch;margin:0 0 34px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin:0 0 44px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px;box-shadow:var(--shadow)}
.stat .k{font-family:ui-monospace,Consolas,monospace;font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--faint);margin:0 0 8px}
.stat .v{font-size:28px;font-weight:800;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.stat .v small{font-size:15px;font-weight:600;color:var(--muted)}
h2{font-size:13px;font-family:ui-monospace,Consolas,monospace;letter-spacing:.16em;text-transform:uppercase;
 color:var(--muted);margin:48px 0 16px;padding-bottom:10px;border-bottom:1px solid var(--line)}
.tablecard{background:var(--panel);border:1px solid var(--line);border-radius:16px;overflow:hidden;box-shadow:var(--shadow)}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14.5px;min-width:600px}
th,td{text-align:left;padding:13px 16px;border-bottom:1px solid var(--line)}
th{font-family:ui-monospace,Consolas,monospace;font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--faint);font-weight:600}
tr:last-child td{border-bottom:none}td.num{font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;text-align:right;color:var(--muted)}
td.feat{font-weight:600}td.exp{color:var(--muted);font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
.chip{display:inline-flex;align-items:center;gap:6px;font-family:ui-monospace,Consolas,monospace;font-size:11px;
 font-weight:600;padding:3px 9px;border-radius:999px;white-space:nowrap}
.chip.ok{color:var(--pass);background:color-mix(in srgb,var(--pass) 16%,transparent)}
.chip.gap{color:var(--gap);background:color-mix(in srgb,var(--gap) 18%,transparent)}
.chip.dnn{color:var(--dnn);background:color-mix(in srgb,var(--dnn) 16%,transparent)}
.dot{width:6px;height:6px;border-radius:50%;background:currentColor}
.faster{color:var(--pass)}.slower{color:var(--faint)}
.note{background:var(--panel2);border:1px solid var(--line);border-left:3px solid var(--accent);
 border-radius:12px;padding:18px 20px;margin:20px 0 0;color:var(--muted);font-size:14.5px}.note b{color:var(--ink)}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:16px}
figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:var(--shadow)}
figure img{display:block;width:100%;height:auto;background:#000}
figcaption{padding:11px 14px;font-size:12.5px}figcaption .t{font-weight:600}
figcaption .s{color:var(--faint);font-family:ui-monospace,Consolas,monospace;font-size:11px}
footer{margin-top:52px;padding-top:22px;border-top:1px solid var(--line);color:var(--faint);font-size:13px}
</style>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="./artifacts", help="dir with results.json + PNG artifacts")
    ap.add_argument("--out", default="./parity-report.html")
    ap.add_argument("--title", default="OpenCV 5 + CUDA + TensorRT — feature parity on my Jetson")
    args = ap.parse_args()

    with open(os.path.join(args.artifacts, "results.json")) as f:
        res = json.load(f)
    dnn = None
    dnn_path = os.path.join(args.artifacts, "dnn_result.json")
    if os.path.exists(dnn_path):
        with open(dnn_path) as f:
            dnn = json.load(f)

    feats = list(res.get("features", []))
    npass = sum(1 for r in feats if r.get("nano_ok"))
    total = len(feats)
    if dnn and dnn.get("nano_ok"):
        npass += 1; total += 1

    # ---- matrix rows ----
    rows = []
    for r in feats:
        ok = r.get("nano_ok")
        chip = '<span class="chip ok"><i class="dot"></i>ok</span>' if ok else '<span class="chip gap"><i class="dot"></i>gap</span>'
        g = "%.2fms" % r["gpu_ms"] if r.get("gpu_ms") else "&mdash;"
        c = "%.2fms" % r["cpu_ms"] if r.get("cpu_ms") else "&mdash;"
        sp = r.get("speedup")
        spc = ('<span class="faster">%.2f&times;</span>' % sp) if (sp and sp >= 1) else \
              ('<span class="slower">%.2f&times;</span>' % sp) if sp else "&mdash;"
        rows.append("<tr><td class=feat>%s</td><td class=exp>%s</td><td>%s</td>"
                    "<td class=num>%s</td><td class=num>%s</td><td class=num>%s</td></tr>"
                    % (html.escape(r["feature"]), html.escape(r.get("modern_hw_expectation", "")), chip, g, c, spc))
    if dnn:
        rows.append("<tr><td class=feat>%s</td><td class=exp>%s</td>"
                    "<td><span class='chip dnn'><i class=dot></i>TensorRT</span></td>"
                    "<td class=num>%.1fms</td><td class=num>&mdash;</td>"
                    "<td class=num><span class=faster>%.0f fps</span></td></tr>"
                    % (html.escape(dnn["feature"]), html.escape(dnn.get("modern_hw_expectation", "")),
                       dnn.get("gpu_ms_per_infer", 0), dnn.get("fps", 0)))

    # ---- gallery ----
    figs = []
    for p in sorted(glob.glob(os.path.join(args.artifacts, "*.png"))):
        name = os.path.basename(p)
        figs.append("<figure><img src=\"%s\" alt=\"%s\"><figcaption><span class=t>%s</span></figcaption></figure>"
                    % (encode_image(p), html.escape(name), html.escape(name)))

    # ---- dnn preds ----
    dnn_block = ""
    if dnn and dnn.get("top5"):
        lis = "".join("<li><b>%s</b> &mdash; <span class=mono>%.3f</span></li>"
                      % (html.escape(str(t["label"])), t["score"]) for t in dnn["top5"])
        dnn_block = ("<h2>GPU DNN inference</h2><div class=note><b>%s</b> at ~%.0f fps on the GPU. Top-5:"
                     "<ul>%s</ul></div>" % (html.escape(dnn.get("engine", "engine")), dnn.get("fps", 0), lis))

    body = """{css}
<div class="wrap">
  <p class="eyebrow">Generated on your own hardware &middot; images stay local</p>
  <h1>Feature parity &mdash; <em>this box</em> vs. a modern GPU vision stack</h1>
  <p class="lede">Every capability run against a live frame from your camera. Present natively where CUDA allows, replaced with a properly-compiled path (TensorRT) where it doesn't.</p>
  <div class="stats">
    <div class="stat"><p class="k">Features present</p><div class="v">{npass}<small> / {total}</small></div></div>
    <div class="stat"><p class="k">OpenCV</p><div class="v mono">{ver}</div></div>
    <div class="stat"><p class="k">CUDA devices</p><div class="v mono">{cuda}</div></div>
    {dnnstat}
  </div>
  <h2>Parity matrix</h2>
  <div class="tablecard"><div class="scroll"><table>
    <thead><tr><th>Feature</th><th>Modern-HW path</th><th>Status</th><th>GPU</th><th>CPU</th><th>vs CPU</th></tr></thead>
    <tbody>{rows}</tbody></table></div></div>
  {dnnblock}
  <h2>Live-sample outputs</h2>
  <div class="gallery">{figs}</div>
  <footer><p class="mono">Generated by generate_report.py from your artifacts. OpenCV {ver}. Your camera frames are embedded in this file only &mdash; keep it local or share it yourself.</p></footer>
</div>""".format(
        css=CSS, npass=npass, total=total, ver=html.escape(str(res.get("opencv_version", "?"))),
        cuda=res.get("cuda_devices", "?"),
        dnnstat=('<div class="stat"><p class="k">GPU DNN</p><div class="v mono">%.0f<small> fps</small></div></div>' % dnn["fps"]) if dnn else "",
        rows="".join(rows), dnnblock=dnn_block, figs="".join(figs))

    with open(args.out, "w") as f:
        f.write(body)
    print("wrote %s  (%d/%d features, %d images embedded)" % (args.out, npass, total, len(figs)))


if __name__ == "__main__":
    main()
