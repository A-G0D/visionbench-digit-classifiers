"""Live Chromium acceptance test. Uses a fresh state directory and a random loopback port."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright, expect


def start(directory):
    proc = subprocess.Popen([sys.executable, "server.py", "--state", directory, "--port", "0"],
                            text=True, stdout=subprocess.PIPE)
    line = proc.stdout.readline().strip()
    assert line.startswith("Visionbench running"), line
    return proc, line.split()[-1]


def run(browser, directory):
    proc, url = start(directory)
    errors = []
    p = browser.new_page(viewport=dict(width=1366, height=920))
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.set_default_timeout(15000)
    def click(label):
        p.get_by_text(label, exact=True).first.click()

    def download(label):
        with p.expect_download() as info:
            click(label)
        return json.loads(info.value.path().read_bytes())

    def upload(m):
        p.locator("input[type=file]").set_input_files(dict(name="example.json",
             mimeType="application/json", buffer=json.dumps(m).encode()))
        click("Validate & import")

    def complete():
        expect(p.locator(".status")).to_have_text("complete", timeout=15000)
    try:
        p.goto(url)
        complete()
        expect(p.locator(".strip canvas")).to_have_count(10)
        click("Measurement details")
        p.keyboard.press("Escape")
        p.locator("#model").select_option("centroid")
        p.locator("#slice").select_option("Light")
        p.locator(".samples button").first.click()
        expect(p.locator("dialog")).to_contain_text("Predicted")
        p.keyboard.press("Escape")
        p.locator('.cell[data-id="00"]').click()
        expect(p.locator("#examples")).to_contain_text("Actual 0 → predicted 0")
        click("Clear cell ×")
        click("Compare slices")
        expect(p.locator("dialog tr")).to_have_count(14)
        p.keyboard.press("Escape")
        click("Run details & fingerprints")
        r = download("Export JSON")
        assert r["models"]["neighbor"]["errors"] == 38
        for width in [320,390,768,1240]:
            p.set_viewport_size(dict(width=width,height=860))
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        print("PASS diagnostics, report download, 4 viewport widths")
        click("Datasets")
        m = download("Manifest")
        click("Import manifest")
        upload({})
        expect(p.locator("#issue")).to_contain_text("vb-1")
        m["name"] = "Optdigits <b>subset</b>"
        m["train"] = m["train"][:600]
        m["split"] += " · first 600 train rows"
        upload(m)
        expect(p.locator("#experiment")).to_be_visible()
        p.locator('[name="percent"]').fill("50")
        p.locator('[name="seed"]').fill("101")
        p.locator('[name="passes"]').fill("1")
        click("Run experiment")
        p.wait_for_url("**/#runs/2")
        complete()
        expect(p.locator("h1")).to_have_text(m["name"])
        assert not p.locator("h1 b").count()
        a = download("Export JSON")
        assert a["config"]["seed"] == 101 and 295<=len(a["train_ids"])<=305
        click("Rerun")
        p.wait_for_url("**/#runs/3")
        complete()
        b = download("Export JSON")
        assert a["selection"]==b["selection"]
        assert sum(s["status"]=="hit" for s in b["stages"])==8
        assert all(b["models"][k]["model"]==v["model"] for k,v in a["models"].items())
        print("PASS invalid import, custom manifest, configured run, cached rerun")
        p.locator("#new").click()
        p.locator('[name="passes"]').fill("10")
        click("Run experiment")
        p.wait_for_url("**/#runs/4")
        click("Cancel run")
        click("Resume run")
        expect(p.locator(".status")).to_have_text("running")
        proc.kill()
        proc.wait()
        proc, url = start(directory)
        p.goto(url+"/#runs/4")
        expect(p.locator(".status")).to_have_text("interrupted")
        click("Resume run")
        complete()
        assert download("Export JSON")["attempts"]==3
        p.locator("#history").select_option("1")
        p.wait_for_url("**/#runs/1")
        expect(p.locator("h1")).to_have_text("Optdigits")
        assert not errors, errors
        print("PASS cancel, resume, hard stop, restart, resume, history, zero page errors")
    finally:
        proc.terminate()
        proc.wait()
        p.close()


if __name__=="__main__":
    with TemporaryDirectory() as directory, sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which("chromium"))
        run(browser, directory)
        browser.close()
