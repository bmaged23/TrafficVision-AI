"""Generate a standalone local review from the frozen evaluation outputs."""

from evaluation.benchmarks.windows import out
import csv
import cv2
import base64


def main():
    names = dict(
        city="Busy urban approach",
        rain="Rain · Interstate 110",
        junction="Close intersection",
        snow="Snowy highway",
        night="Singapore at night",
        bridge="Bridge at night",
    )
    rows = list(csv.DictReader((out / "metrics.csv").open()))
    flags = list(csv.DictReader((out / "flags.csv").open()))
    assert len(rows) == 6 and len(flags) == 41
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>TrafficVision | Independent evaluation</title>
    <style>body{background:#101820;color:#eef6fa;margin:4% auto;max-width:1120px;padding:0 20px;font:16px/1.5 system-ui}h1{font-size:clamp(28px,4vw,48px);line-height:1.12}h2{margin-top:36px}b,a,small{color:#7fe4cb}p{max-width:870px}table{border-collapse:collapse;width:100%;text-align:right}td,th{padding:9px;border-bottom:1px solid #374857}td:first-child,th:first-child{text-align:left}.alert{color:#ffbe80}select{font:inherit;padding:7px;margin:6px;border-radius:6px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(465px,100%),1fr));gap:15px}article{background:#1b2835;padding:11px;border-radius:9px}img{width:100%}footer{margin-top:45px;font-size:14px;color:#b1bfce}</style>
    <small>TRAFFICVISION AI &nbsp; / &nbsp; V5 RECOVERY &nbsp; / &nbsp; PHASE 1</small>
    <h1>Small plates disappear in the city scene</h1>
    <p>V4 proposed 979 boxes on 16 city tracks. All were narrower than 25 pixels. The highest V5 score was 0.122, below the frozen 0.138 cutoff. Without an accepted frame, recovery cannot restore a track. See city tracks 2, 6 and 10 below.</p>
    <p><b>600 frames · 2,434 proposals · 52 additional boxes · 48 → 32 decision changes</b></p>
    <div style="overflow:auto"><table><tr><th>Scene</th><th>V4 boxes</th><th>V5 kept</th><th>Recovery kept</th><th>Changes before → after</th></tr>"""
    for r in rows:
        cls = "alert" if r["scene"] == "city" else ""
        html += f"""<tr class="{cls}"><td>{names[r["scene"]]}</td><td>{r["V4"]}</td><td>{r["V5"]}</td><td>{r["recovery"]}</td><td>{r["changes_before"]} → {r["changes_after"]}</td></tr>"""
    html += """</table></div><p>Each clip contributed 100 consecutive frames. Counts include repeated views. Changes count consecutive proposals on the same track switching between kept and rejected. These clips lack ground truth, so the counts cannot establish precision or recall. The input to OCR normally requires 25 pixels of width. Detection and verification were tested without OCR.</p>
    <h2>Review repeated decisions</h2>
    <p>Each strip shows the first, middle and last matching proposal. Blocked tracks have at least ten proposals and no accepted boxes. Recovered tracks show three or more additions. Accepted tracks show at least three final acceptances with fewer than three additions. These are review flags, not ground truth.</p>
    <label>Scene <select id="scene"><option value="">All scenes</option>"""
    for key, val in names.items():
        html += f'<option value="{key}">{val}</option>'
    html += """</select></label><label>Decision <select id="decision"><option value="">All decisions</option><option>blocked</option><option>accepted</option><option>recovered</option></select></label><span id="count"></span><section>"""
    for r in flags:
        i = int(r["id"])
        j = i % 18
        panel = cv2.imread(str(out / f"flags-{i - j}.jpg"))[
            j // 2 * 99 : j // 2 * 99 + 76, j % 2 * 510 : j % 2 * 510 + 510
        ]
        data = base64.b64encode(cv2.imencode(".jpg", panel)[1]).decode()
        html += f"""<article data-scene="{r["scene"]}" data-kind="{r["flag"]}"><b>{names[r["scene"]]} · #{r["track"]}</b> &nbsp; {r["flag"]} ({r["count"]})<br><img alt="Three candidate regions" src="data:image/jpeg;base64,{data}"><br>Frames {r["frame1"]}, {r["frame2"]}, {r["frame3"]}</article>"""
    html += """</section><script>
    const scene=document.querySelector('#scene'),kind=document.querySelector('#decision');
    function filter(){let n=0;for(const a of document.querySelectorAll('article')){a.hidden=!!((scene.value&&scene.value!==a.dataset.scene)||(kind.value&&kind.value!==a.dataset.kind));if(!a.hidden)n++} document.querySelector('#count').textContent=n+' tracks';}
    scene.onchange=kind.onchange=filter;filter()
    </script><footer>Source frames were cropped and resized. Bridge begins at six seconds, normalized to 30 fps. Other clips start at frame zero.
    <ul><li><a href="https://github.com/anmspro/Traffic-Signal-Violation-Detection-System/tree/master/Resources">anmspro traffic resources</a> · CCTV Footage, Roads and Traffic IP Camera video</li>
    <li><a href="https://commons.wikimedia.org/wiki/File:Interstate_110_during_atmospheric_river_-_February_2024_-_Sarah_Stierch.webm">Interstate 110</a> · Missvain / Sarah Stierch · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></li>
    <li><a href="https://commons.wikimedia.org/wiki/File:Clementi_Road,_Singapore,_at_night_-_20141102.webm">Clementi Road</a> · Jacklee · <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0, including adapted crops</a></li>
    <li><a href="https://commons.wikimedia.org/wiki/File:Traffic_on_bridge_at_night.webm">Traffic on bridge at night</a> · YouTube Editor · <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a></li></ul></footer>"""
    (out / "Phase1.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
