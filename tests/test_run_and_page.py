"""power/run.py and scripts/results_page.py, without a workload binary."""

import copy
import shutil
import glob
import json
import os
import re
import sys
import time

import pytest

import power
import results_page
import run

RESULT = {
    "id": "gemm/intel_core_i7_12700k/cpu/host/f64/n=128/2026-12-12T18:00:00Z",
    "model_id": "gemm",
    "hardware_id": "intel_core_i7_12700k",
    "variant": "f64",
    "conditions": {
        "batch_size": 1,
        "warmup_iterations": 100,
        "test_iterations": 1000,
        "backend": "cpu",
        "memory_space": "host",
        "parameters": {"n": 128},
    },
    "latency": {"mean_ms": 0.35, "p50_ms": 0.35, "p99_ms": 0.38, "max_ms": 0.43},
    "precision": {"number_format": "f64", "reference_format": "f80", "max_rel_error": 4.4e-16},
    "timestamp": "2026-12-12T18:00:00Z",
}


class FakeBackend(power.Backend):
    name, total_rail, source, scope = "jetson", "VDD_IN", "ina3221", "module"


def test_energy_per_update_subtracts_idle():
    # 2 W above idle for 10 s over 1000 updates is 20 mJ an update.
    assert run.energy_per_update_mj(6.0, 4.0, 10.0, 1000) == pytest.approx(20.0)
    assert run.energy_per_update_mj(6.0, None, 10.0, 1000) == pytest.approx(60.0)
    assert run.energy_per_update_mj(6.0, 4.0, 10.0, 0) is None


def test_add_power_fills_the_schema_fields():
    r = copy.deepcopy(RESULT)
    note = run.add_power(r, FakeBackend(), [6.0] * 20, {"mean_w": 4.0}, 10.0)
    p = r["power"]
    assert p["mean_watts"] == 6.0 and p["idle_watts"] == 4.0 and p["idle_subtracted"]
    assert p["energy_per_inference_mj"] == pytest.approx(20.0)
    assert (p["source"], p["scope"], p["rail"]) == ("ina3221", "module", None)
    assert "20 samples" in note
    run.validate(r)


def test_add_power_refuses_a_short_window():
    r = copy.deepcopy(RESULT)
    note = run.add_power(r, FakeBackend(), [6.0] * 3, None, 0.05)
    assert "power" not in r
    assert "--duration" in note


def test_sampler_window_selects_by_time():
    s = power.Sampler(power.Backend())
    s.samples = [(t, float(t), {}) for t in range(10)]
    assert s.window(2.5, 5.0) == [3.0, 4.0, 5.0]


def test_safe_name():
    assert run.safe_name(RESULT) == "gemm_cpu_host_f64_n128_20261212T180000Z.json"


def _write(tmp_path, machine, session, result):
    d = tmp_path / machine / session
    d.mkdir(parents=True, exist_ok=True)
    (d / run.safe_name(result)).write_text(json.dumps(result))


def _charts(results):
    """Every class's pages, joined: the charts the tests look for."""
    return "\n".join(text for c in results_page.classes(results)
                     for text in results_page.render_class(c, results).values())


def test_page_from_results(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "2026-12-12", RESULT)
    results = results_page.load(str(tmp_path))
    text = _charts(results)
    assert "# Matrix product (gemm)" in text and "\n## n = 128" in text
    row, = results_page.index_rows(results)
    assert (row["machine"], row["session"], row["backend"], row["memory_space"], row["format"],
            row["parameters"], row["p50_ms"], row["p99_ms"], row["max_ms"], row["energy_mj"]) == (
        "intel_core_i7_12700k", "2026-12-12", "cpu", "host", "f64", {"n": 128}, 0.35, 0.38, 0.43, None)


def test_the_results_page_has_charts_and_no_tables(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "2026-12-12", RESULT)
    results = results_page.load(str(tmp_path))
    pages = results_page.render_class(results_page.classes(results)[0], results)
    text = pages["latency.md"]
    assert "<svg" in text and "](../data/README.md)" in text
    overview = results_page.render_overview(results)
    for page in (text, pages["energy.md"], overview):   # tables only on the summary and data pages
        assert not any(line.startswith("|") for line in page.splitlines())


def test_the_data_page_holds_every_row_in_its_table(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "s1", RESULT)
    _write(tmp_path, "intel_core_i7_12700k", "s2", dict(RESULT, timestamp="2026-12-13T18:00:00Z"))
    text = results_page.render_data(results_page.load(str(tmp_path)))
    payload = text[text.index('id="eaw-data">') + len('id="eaw-data">'):]
    data = json.loads(payload[:payload.index("</script>")])
    assert [r["session"] for r in data["rows"]] == ["s1", "s2"] and data["params"] == ["n"]
    assert "textContent" in text and "innerHTML" not in text


def test_the_data_page_never_closes_its_script_early(tmp_path):
    r = copy.deepcopy(RESULT)
    r["conditions"]["parameters"] = {"n": 128, "note": "<!--<script></script><b>"}
    _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    text = results_page.render_data(results_page.load(str(tmp_path)))
    start = text.index('id="eaw-data">') + len('id="eaw-data">')
    payload = text[start:text.index("</script>", start)]
    assert "<" not in payload
    assert json.loads(payload)["rows"][0]["parameters"]["note"] == "<!--<script></script><b>"


def test_the_index_has_a_column_per_parameter(tmp_path):
    import csv, io
    _write(tmp_path, "intel_core_i7_12700k", "s1", RESULT)
    e = copy.deepcopy(RESULT)
    e["model_id"] = "eskf"
    e["conditions"]["parameters"] = {"landmarks": 8}
    _write(tmp_path, "intel_core_i7_12700k", "s1", e)
    rows = results_page.index_rows(results_page.load(str(tmp_path)))
    table = list(csv.DictReader(io.StringIO(results_page.render_index_csv(rows))))
    assert [(t["workload"], t["n"], t["landmarks"]) for t in table] == [("eskf", "", "8"),
                                                                        ("gemm", "128", "")]
    assert float(table[1]["p50_ms"]) == 0.35
    assert json.loads(results_page.render_index_json(rows))["rows"] == rows


def test_page_check_detects_a_stale_page(tmp_path):
    res, page = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    assert results_page.main(["--results", str(res), "--pages-dir", str(page)]) == 0
    assert results_page.main(["--check", "--results", str(res), "--pages-dir", str(page)]) == 0
    assert (page / "data" / "README.md").exists() and (page / "gemm" / "README.md").exists()
    assert (res / "index.csv").exists()
    other = dict(RESULT, timestamp="2026-12-12T19:00:00Z")
    _write(res, "intel_core_i7_12700k", "s1", other)
    assert results_page.main(["--check", "--results", str(res), "--pages-dir", str(page)]) == 1


def test_the_check_covers_the_index(tmp_path):
    res, page = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    assert results_page.main(["--results", str(res), "--pages-dir", str(page)]) == 0
    (res / "index.json").write_text("{}")
    assert results_page.main(["--check", "--results", str(res), "--pages-dir", str(page)]) == 1


def test_invalid_result_is_rejected(tmp_path):
    bad = dict(RESULT, conditions=dict(RESULT["conditions"], memory_space="pinned"))
    _write(tmp_path, "intel_core_i7_12700k", "s1", bad)
    with pytest.raises(ValueError, match="not a valid BenchmarkResult"):
        results_page.load(str(tmp_path))


def test_machine_folder_must_match(tmp_path):
    _write(tmp_path, "nvidia_jetson_orin_nano_8gb", "s1", RESULT)
    with pytest.raises(ValueError, match="is not its folder"):
        results_page.load(str(tmp_path))


def test_committed_page_is_up_to_date():
    assert results_page.main(["--check"]) == 0


def test_committed_results_folder_exists():
    assert os.path.isdir(results_page.RESULTS)


def test_a_sampling_error_leaves_the_power_out():
    r = copy.deepcopy(RESULT)
    note = run.add_power(r, FakeBackend(), [6.0] * 20, None, 10.0, error=OSError("gone"))
    assert "power" not in r and "sampling failed: gone" in note


def test_sampler_keeps_a_read_error():
    class Failing(power.Backend):
        name = "failing"

        def read(self):
            raise OSError("rail vanished")

    s = power.Sampler(Failing(), rate_hz=1000).start()
    s._thread.join(timeout=5)
    s.stop()
    assert isinstance(s.error, OSError)


def test_window_length_comes_from_the_workload(tmp_path):
    script = tmp_path / "w.py"
    script.write_text(
        "import sys, json\n"
        "print('eaw: timed begin', file=sys.stderr, flush=True)\n"
        "print('eaw: timed end 12.5', file=sys.stderr, flush=True)\n"
        "print(json.dumps({'ok': 1}))\n")
    out, t0, t1, wall = run.run_workload([sys.executable, str(script)])
    assert json.loads(out) == {"ok": 1} and wall == 12.5 and t1 >= t0


def test_unique_path_never_overwrites(tmp_path):
    p = tmp_path / "a.json"
    assert run.unique_path(str(p)) == str(p)
    p.write_text("{}")
    assert run.unique_path(str(p)) == str(tmp_path / "a-2.json")


def test_coerced_values_render_as_numbers(tmp_path):
    r = copy.deepcopy(RESULT)
    r["latency"]["p50_ms"] = "0.35"
    _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    row, = results_page.index_rows(results_page.load(str(tmp_path)))
    assert row["p50_ms"] == 0.35


def test_page_in_the_current_directory(tmp_path, monkeypatch):
    res = tmp_path / "results"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    monkeypatch.chdir(tmp_path)
    assert results_page.main(["--results", str(res), "--pages-dir", "."]) == 0
    assert (tmp_path / "README.md").exists() and (tmp_path / "gemm" / "README.md").exists()


def test_a_failed_idle_measurement_raises():
    class FailsLater(power.Backend):
        name, n = "fails-later", 0

        def read(self):
            self.n += 1
            if self.n > 3:
                raise OSError("rail vanished")
            return 5.0, {}

    with pytest.raises(RuntimeError, match="idle sampling failed"):
        power.measure_idle(FailsLater(), 0.3, rate_hz=100)


def test_page_is_utf8(tmp_path):
    res, page = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    assert results_page.main(["--results", str(res), "--pages-dir", str(page)]) == 0
    assert "·".encode("utf-8") in (page / "gemm" / "latency.md").read_bytes()


def test_ina232_found_by_name(tmp_path):
    for i, name in enumerate(["emc2305", "ina232"]):
        d = tmp_path / ("hwmon%d" % i)
        d.mkdir()
        (d / "name").write_text(name + "\n")
        (d / "power1_input").write_text("9960000\n")
    be = power.Ina232Backend(root=str(tmp_path))
    assert be.read() == (pytest.approx(9.96), {"board input": pytest.approx(9.96)})
    assert (be.source, be.scope) == ("ina232", "board")


def test_ina232_missing(tmp_path):
    with pytest.raises(RuntimeError, match="ina232"):
        power.Ina232Backend(root=str(tmp_path))


POWERMETRICS_TEXT = """*** Sampled system activity (Sat Dec 12 14:00:00 2026 -0500) (102.31ms elapsed) ***

**** Processor usage ****

CPU Power: 1200 mW
GPU Power: 300 mW
ANE Power: 0 mW
Combined Power (CPU + GPU + ANE): 1500 mW

**** GPU usage ****
"""


def _fake_powermetrics(tmp_path, blocks, then_sleep=30):
    script = tmp_path / "pm.py"
    script.write_text(
        "import sys, time\n"
        "text = %r\n"
        "for _ in range(%d):\n"
        "    sys.stdout.write(text); sys.stdout.flush(); time.sleep(0.02)\n"
        "time.sleep(%d)\n" % (POWERMETRICS_TEXT, blocks, then_sleep))
    return [sys.executable, str(script)]


def test_powermetrics_parses_combined_power(tmp_path):
    be = power.PowermetricsBackend(cmd=_fake_powermetrics(tmp_path, 3))
    try:
        deadline = time.monotonic() + 5
        while len(be._new) < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        total, rails = be.read()
        assert total == pytest.approx(1.5)
        assert rails == {"CPU": pytest.approx(1.2), "GPU": pytest.approx(0.3), "ANE": 0.0}
        assert be.read() == (None, {})  # nothing new since
        assert (be.source, be.scope) == ("powermetrics", "package")
    finally:
        be.close()
    assert be.proc.poll() is not None


def test_powermetrics_without_root_explains(tmp_path):
    script = tmp_path / "nosudo.py"
    script.write_text("import sys\nsys.stderr.write('sudo: a password is required\\n')\nsys.exit(1)\n")
    with pytest.raises(RuntimeError, match="password is required.*sudoers"):
        power.PowermetricsBackend(cmd=[sys.executable, str(script)], first_sample_s=5)


def test_parameter_sets_sort_as_numbers(tmp_path):
    for n in (1024, 64, 256):
        r = copy.deepcopy(RESULT)
        r["conditions"]["parameters"] = {"n": n}
        r["timestamp"] = "2026-12-12T18:00:%02dZ" % (n % 60)
        _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    text = _charts(results_page.load(str(tmp_path)))
    assert text.index("\n## n = 64") < text.index("\n## n = 256") < text.index("\n## n = 1024")


def test_powermetrics_exit_mid_run_is_an_error(tmp_path):
    be = power.PowermetricsBackend(cmd=_fake_powermetrics(tmp_path, 3, then_sleep=0))
    try:
        deadline = time.monotonic() + 5
        while not be._ended and time.monotonic() < deadline:
            time.sleep(0.02)
        assert be.read()[0] == pytest.approx(1.5)  # the samples it did print
        with pytest.raises(RuntimeError, match="powermetrics stopped"):
            be.read()
    finally:
        be.close()


def test_powermetrics_command_matches_the_documented_rule():
    doc = open(os.path.join(results_page.PAGES, "..", "getting-started",
                            "running.md"), encoding="utf-8").read()
    cmd = power.PowermetricsBackend.COMMAND[2:]  # after sudo -n
    rule = " ".join(cmd).replace(",", "\\,")
    assert "NOPASSWD: " + rule in doc


import charts  # noqa: E402
import peaks  # noqa: E402


def test_one_style_block_and_hover_titles(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "2026-12-12", RESULT)
    results = results_page.load(str(tmp_path))
    pages = results_page.render_class(results_page.classes(results)[0], results)
    assert all(page.count("<style>") == 1 for page in pages.values())   # one per page
    text = pages["latency.md"]
    assert "<title>i7-12700K · cpu generic · host, gemm n = 128 (f64): p50 0.35 ms</title>" in text


def test_a_chart_is_one_raw_html_block():
    # A blank line would end the HTML block, and it must open with a block-level tag:
    # a line opening with <svg> is a paragraph to Markdown.
    fig = charts.latency_chart("t", [("M", "cpu · host", "tip", RESULT["latency"])])
    assert "\n\n" not in fig
    assert fig.startswith(charts.FIGURE_OPEN + "<svg") and fig.endswith("</svg>" + charts.FIGURE_CLOSE)


def test_every_chart_in_docs_opens_its_own_html_block():
    """On the site, a chart parsed as a paragraph runs its labels through smartypants,
    whose sentence parser overflowed its stack on the MSCKF and tracking pages: they
    rendered empty. Each chart must open a line with the figure's div."""
    pages = glob.glob(os.path.join(results_page.ROOT, "docs", "**", "*.md"), recursive=True)
    assert pages
    for path in pages:
        text = open(path, encoding="utf-8").read()
        for m in re.finditer(r'<svg class="eaw-chart"', text):
            start = text.rfind("\n", 0, m.start()) + 1
            assert text[start:m.start()] == charts.FIGURE_OPEN, (path, text[start:m.start() + 30])


def test_the_floor_keeps_the_smallest_bar_visible():
    svg = charts.latency_chart("t", [("M", "a", "tip", {"p50_ms": 1.05, "p99_ms": 2.0,
                                                         "max_ms": 300.0})])
    assert ">0.1</text>" in svg and ">1000</text>" in svg  # floor 0.1, not 1


def test_charts_use_each_machines_newest_session(tmp_path):
    old = copy.deepcopy(RESULT)
    new = dict(copy.deepcopy(RESULT), timestamp="2026-12-13T18:00:00Z")
    new["latency"] = dict(new["latency"], p50_ms=0.25)
    _write(tmp_path, "intel_core_i7_12700k", "2026-12-12", old)
    _write(tmp_path, "intel_core_i7_12700k", "2026-12-13", new)
    results = results_page.load(str(tmp_path))
    text = _charts(results)
    assert "p50 0.25 ms" in text and "p50 0.35 ms" not in text
    assert [r["session"] for r in results_page.index_rows(results)] == ["2026-12-12", "2026-12-13"]


def _sweep_result(k, space="host", backend="cpu", p50=1.0):
    r = copy.deepcopy(RESULT)
    r["model_id"] = "eskf"
    r["conditions"].update(parameters={"landmarks": k}, memory_space=space, backend=backend)
    r["latency"] = dict(r["latency"], p50_ms=p50 * k)
    r["timestamp"] = "2026-12-12T18:%02d:00Z" % k
    return r


def test_a_one_parameter_sweep_gets_a_line_chart_with_its_budget(tmp_path):
    for k in (1, 2, 4, 8):
        _write(tmp_path, "intel_core_i7_12700k", "s1", _sweep_result(k))
    text = _charts(results_page.load(str(tmp_path)))
    assert "eskf, f64: latency against landmarks" in text
    assert text.index("latency against landmarks") < text.index("## landmarks = 8")
    assert 'class="budget"' in text and "200 Hz" in text
    assert text.count('class="s1 dot"') == 4


def test_two_sizes_are_not_a_sweep(tmp_path):
    for k in (1, 2):
        _write(tmp_path, "intel_core_i7_12700k", "s1", _sweep_result(k))
    assert "latency against" not in _charts(results_page.load(str(tmp_path)))


def test_sweep_panels_are_per_machine_with_a_line_per_space():
    pts = lambda s: [(k, {"p50_ms": s * k}, "tip") for k in (1, 2, 4)]
    svg = charts.sweep_chart("t", "k", [("Jetson", "cuda", {"host": pts(1), "device": pts(3)}),
                                        ("i7", "cpu", {"host": pts(2)})], (5.0, "budget"))
    assert svg.count('class="panel"') == 2 and ">Jetson · cuda</text>" in svg and ">i7</text>" in svg
    assert svg.count('class="line l1"') == 2 and svg.count('class="line l2"') == 1
    assert svg.count('class="budget"') == 2
    assert "\n\n" not in svg


def test_long_machine_names_wrap():
    assert charts._wrap("Jetson Orin Nano", 106) == ["Jetson Orin", "Nano"]
    assert charts._wrap("i7-12700K", 106) == ["i7-12700K"]


def test_a_hardware_id_without_a_display_name_stays_in_its_column():
    width = charts.MACHINE_W - 12
    lines = charts._wrap("nvidia_jetson_agx_orin_64gb", width)
    assert len(lines) > 1 and "".join(lines) == "nvidia_jetson_agx_orin_64gb"
    assert all(len(l) * charts.BOLD_W <= width for l in lines)
    lines = charts._wrap("a" * 40, width)                    # no underscore: cut at the width
    assert "".join(lines) == "a" * 40 and all(len(l) * charts.BOLD_W <= width for l in lines)


def test_a_chart_skips_values_a_log_axis_cannot_show():
    svg = charts.latency_chart("t", [("M", "a", "tip", {"p50_ms": -1.0, "p99_ms": 0.0,
                                                         "max_ms": 2.0})])
    assert svg.count("<path") == 1 and "max 2 ms" in svg
    assert charts.latency_chart("t", [("M", "a", "tip", {"p50_ms": -1.0})]) == ""


def test_many_rows_grow_the_chart_downward_and_keep_bars_positive():
    import re
    groups = [("M%d" % i, "cpu · host", "tip", {"p50_ms": 1.0, "p99_ms": 2.0, "max_ms": 3.0})
              for i in range(60)]
    svg = charts.latency_chart("t", groups)
    width, height = map(int, re.search(r'viewBox="0 0 (\d+) (\d+)"', svg).groups())
    assert width == charts.WIDTH and height > 60 * (3 * charts.BAR + 2 * charts.GAP)
    for d in re.findall(r'<path class="s\d bar" d="([^"]+)"', svg):
        assert float(re.search(r"h(-?[\d.]+)", d).group(1)) >= 0   # length before the end
        assert float(re.search(r"a(-?[\d.]+)", d).group(1)) > 0    # the rounded end's radius
    assert svg.count("<path") == 180


def test_machines_label_segments_with_spacers_between():
    import re
    groups = [("Mac mini M2", "cpu · host", "a", {"p50_ms": 1.0}),
              ("Mac mini M2", "metal · device", "b", {"p50_ms": 2.0}),
              ("i7-12700K", "cpu · host", "c", {"p50_ms": 3.0})]
    svg = charts.latency_chart("t", groups)
    assert svg.count('class="machine"') == 2        # each machine named once
    assert svg.count(">cpu · host</text>") == 2 and svg.count(">metal · device</text>") == 1
    spacers = re.findall(r'<line class="axis" x1="0" x2="\d+" y1="([\d.]+)"', svg)
    assert len(spacers) == 1                        # one hairline, between the two segments
    rows = [float(y) for y in re.findall(r'<path class="s1 bar" d="M[\d.]+ ([\d.]+)', svg)]
    assert rows[0] < rows[1] < float(spacers[0]) < rows[2]


def test_a_machine_with_two_device_backends_gets_a_panel_each(tmp_path):
    for k in (1, 2, 4):
        _write(tmp_path, "intel_core_i7_12700k", "s1", _sweep_result(k))
        _write(tmp_path, "intel_core_i7_12700k", "s1", _sweep_result(k, "device", "cuda", 3.0))
        _write(tmp_path, "intel_core_i7_12700k", "s1", _sweep_result(k, "device", "vulkan", 5.0))
    text = _charts(results_page.load(str(tmp_path)))
    assert ">i7-12700K · cuda</text>" in text and ">i7-12700K · vulkan</text>" in text
    assert text.count('class="line l1"') == 2 and text.count('class="line l2"') == 2


def test_the_pages_link_to_each_other_where_they_are_written(tmp_path):
    res, pages = tmp_path / "results", tmp_path / "site" / "r"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 0
    overview, data = (pages / "README.md").read_text(), (pages / "data" / "README.md").read_text()
    summary, latency, energy = ((pages / "gemm" / n).read_text() for n in results_page.CLASS_PAGES)
    assert "](gemm/README.md)" in overview and "](data/README.md)" in overview
    assert "](../README.md)" in summary and "](../data/README.md)" in summary
    assert "](latency.md)" in summary and "](energy.md)" in summary and "xue.md" not in summary
    # The site's routes: the summary is the folder's index, the others a folder below it.
    assert '<a href="../data/?workload=gemm">' in summary
    assert '<a href="../../data/?workload=gemm">' in latency
    assert "](README.md)" in latency and "](README.md)" in energy
    assert '<a href="../../data/?workload=gemm">' in energy
    assert "](../README.md)" in data


def test_each_class_gets_its_page_in_the_overview_order(tmp_path):
    for k in (1, 2, 4):
        _write(tmp_path, "intel_core_i7_12700k", "s1", _sweep_result(k))
    _write(tmp_path, "intel_core_i7_12700k", "s1", RESULT)
    other = copy.deepcopy(RESULT)
    other["model_id"] = "softmax"
    _write(tmp_path, "intel_core_i7_12700k", "s1", other)
    results = results_page.load(str(tmp_path))
    assert [c["name"] for c in results_page.classes(results)] == ["gemm", "eskf", "softmax"]
    gemm = "\n".join(results_page.render_class(results_page.classes(results)[0], results).values())
    assert "landmarks" not in gemm and "softmax" not in gemm   # a page holds its class only
    overview = results_page.render_overview(results)
    assert (overview.index("(gemm/README.md)") < overview.index("(eskf/README.md)")
            < overview.index("(softmax/README.md)"))


def test_a_workload_named_like_a_reserved_page_gets_another_name(tmp_path):
    r = copy.deepcopy(RESULT)
    r["model_id"] = "data"
    _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    names = [c["name"] for c in results_page.classes(results_page.load(str(tmp_path)))]
    assert names == ["data-workload"]


def test_a_workload_id_never_names_a_path_outside_the_pages(tmp_path):
    for w in ("../getting-started/running", "Data", "data!"):
        r = copy.deepcopy(RESULT)
        r["model_id"] = w
        d = tmp_path / "intel_core_i7_12700k" / "s1"   # named here: safe_name keeps the leading ".."
        d.mkdir(parents=True, exist_ok=True)
        (d / ("r%d.json" % len(w))).write_text(json.dumps(r))
    results = results_page.load(str(tmp_path))
    names = sorted(c["name"] for c in results_page.classes(results))
    assert names == ["data-workload", "data-workload2", "getting-started-running"]
    files = results_page.outputs(results, str(tmp_path / "pages"), str(tmp_path / "idx"))
    assert all(os.path.realpath(p).startswith(str(tmp_path)) and ".." not in p for p in files)


def test_a_page_no_class_needs_is_removed_and_the_check_reports_it(tmp_path):
    res, pages = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 0
    (pages / "old.md").write_text("# Old\n\n" + results_page.MARKER + "\n")
    (pages / "notes.md").write_text("# Hand-written\n")
    assert results_page.main(["--check", "--results", str(res), "--pages-dir", str(pages)]) == 1
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 0
    assert not (pages / "old.md").exists() and (pages / "notes.md").exists()
    assert results_page.main(["--check", "--results", str(res), "--pages-dir", str(pages)]) == 0


def test_the_data_page_presets_its_menus_from_the_link():
    assert "URLSearchParams(window.location.search)" in results_page.DATA_TABLE_JS


def test_text_parameters_sort_as_text(tmp_path):
    r = copy.deepcopy(RESULT)
    r["conditions"]["parameters"] = {"n": 128, "mode": "zeta"}
    _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    rows = results_page.index_rows(results_page.load(str(tmp_path)))
    assert results_page._numeric_params(rows) == ["n"]   # mode sorts as text, n as a number
    text = results_page.render_data(results_page.load(str(tmp_path)))
    assert '"numeric":["n"]' in text


def test_the_table_shows_every_index_column():
    for k in results_page.INDEX_FIELDS + results_page.INDEX_TAIL:
        assert "k: '%s'" % k in results_page.DATA_TABLE_JS, k


def test_a_preset_link_encodes_the_workload_id(tmp_path):
    r = copy.deepcopy(RESULT)
    r["model_id"] = "a+b&c#d"
    _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    assert '<a href="../data/?workload=a%2Bb%26c%23d">' in results_page.render_class(cls, results)["README.md"]


def test_outputs_that_resolve_to_one_file_are_refused(tmp_path):
    res, pages = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    (pages / "data").mkdir(parents=True)
    (pages / "data" / "README.md").symlink_to(pages / "README.md")
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 2
    assert not (pages / "README.md").exists()


def test_a_page_that_only_quotes_the_marker_is_kept(tmp_path):
    res, pages = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 0
    (pages / "how.md").write_text("# How\n\n```\n" + results_page.MARKER + "\n```\n\nMore.\n")
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 0
    assert (pages / "how.md").exists()


def test_a_page_whose_last_line_only_ends_with_the_marker_is_kept(tmp_path):
    res, pages = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 0
    (pages / "how.md").write_text("# How\n\nExample: " + results_page.MARKER + "\n")
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 0
    assert (pages / "how.md").exists()


def test_a_hand_written_page_with_a_class_name_is_never_overwritten(tmp_path, monkeypatch):
    res, pages = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    pages.mkdir()
    (pages / "gemm.md").write_text("# My notes on gemm\n")   # the route of gemm/README.md
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 2
    assert (pages / "gemm.md").read_text() == "# My notes on gemm\n"
    assert not (pages / "README.md").exists()
    # The same with the folder given as a relative path that is not normalized.
    monkeypatch.chdir(tmp_path)
    assert results_page.main(["--results", str(res), "--pages-dir", "./pages"]) == 2
    assert not (pages / "README.md").exists()
    (pages / "gemm.md").unlink()
    (pages / "gemm").mkdir()
    (pages / "gemm" / "latency.md").write_text("# My latency notes\n")
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 2
    assert (pages / "gemm" / "latency.md").read_text() == "# My latency notes\n"


def test_a_generated_single_page_from_before_is_replaced_by_the_folder(tmp_path):
    res, pages = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", RESULT)
    pages.mkdir()
    (pages / "gemm.md").write_text("# gemm\n\n" + results_page.MARKER + "\n")
    assert results_page.main(["--results", str(res), "--pages-dir", str(pages)]) == 0
    assert not (pages / "gemm.md").exists() and (pages / "gemm" / "README.md").exists()


def test_a_swept_workload_gets_bar_charts_at_its_chosen_sizes_only(tmp_path):
    for k in (1, 8, 32, 64, 256):
        _write(tmp_path, "intel_core_i7_12700k", "s1", _sweep_result(k))
    text = _charts(results_page.load(str(tmp_path)))
    heads = [l for l in text.splitlines() if l.startswith("## landmarks")]
    assert heads == ["## landmarks = 8", "## landmarks = 64", "## landmarks = 256"]
    assert "Bar charts at landmarks = 8, 64 and 256" in text
    assert text.count('class="s1 dot"') == 5   # the sweep still has every size


def test_a_workload_without_chosen_sizes_keeps_every_bar_chart(tmp_path):
    assert "softmax" not in results_page.BAR_SIZES
    for n in (64, 128, 256, 1024):
        r = copy.deepcopy(RESULT)
        r["model_id"] = "softmax"
        r["conditions"]["parameters"] = {"n": n}
        r["timestamp"] = "2026-12-12T18:%02d:00Z" % (n % 60)
        _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    text = _charts(results_page.load(str(tmp_path)))
    assert text.count("\n## n = ") == 4 and "Bar charts at" not in text


def test_gemm_gets_bar_charts_at_its_chosen_sizes(tmp_path):
    for n in (32, 64, 128, 256, 1024):
        r = copy.deepcopy(RESULT)
        r["conditions"]["parameters"] = {"n": n}
        r["timestamp"] = "2026-12-12T18:%02d:00Z" % (n % 60)
        _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    text = _charts(results_page.load(str(tmp_path)))
    assert [l for l in text.splitlines() if l.startswith("## n = ")] == [
        "## n = 64", "## n = 256", "## n = 1024"]


def _cpu_result(n, runtime, threads, p50, hw="intel_core_i7_12700k"):
    r = copy.deepcopy(RESULT)
    r["hardware_id"] = hw
    r["conditions"].update(parameters={"n": n}, runtime_version=runtime)
    if threads:
        r["conditions"]["threads"] = threads
    r["latency"] = dict(r["latency"], p50_ms=p50 * n)
    r["timestamp"] = "2026-12-13T%02d:%02d:%02dZ" % (n % 24, len(runtime), threads or 0)  # a file per build
    return r


def test_cpu_builds_are_told_apart_by_runtime_and_threads():
    k = results_page.cpu_build
    assert k({"runtime_version": "MTL5 generic"}) == ("generic", "generic")
    assert k({"runtime_version": "MTL5 native SIMD", "threads": 1}) == ("simd", "simd")
    assert k({"runtime_version": "MTL5 native SIMD", "threads": 8}) == ("simd-mt", "simd ×8")
    assert k({"runtime_version": "MTL5 over openblas", "threads": 6}) == ("blas", "openblas ×6")
    assert k({"runtime_version": "MTL5 over Accelerate"}) == ("blas", "Accelerate")


def test_several_cpu_builds_get_their_own_chart_and_the_fastest_meets_the_device(tmp_path):
    J = "nvidia_jetson_orin_nano_8gb"
    for n in (64, 256, 1024):
        _write(tmp_path, "nvidia_jetson_orin_nano_8gb", "s1", _cpu_result(n, "MTL5 generic", None, 4.0, J))
        _write(tmp_path, "nvidia_jetson_orin_nano_8gb", "s1", _cpu_result(n, "MTL5 native SIMD", 6, 0.5, J))
        _write(tmp_path, "nvidia_jetson_orin_nano_8gb", "s1", _cpu_result(n, "MTL5 over openblas", 6, 1.0, J))
        d = _cpu_result(n, "Orin", None, 0.1, J)
        d["conditions"].update(backend="cuda", memory_space="device")
        _write(tmp_path, "nvidia_jetson_orin_nano_8gb", "s1", d)
    text = _charts(results_page.load(str(tmp_path)))
    assert "the CPU builds, latency against n" in text
    assert ">simd ×6</text>" in text and ">openblas ×6</text>" in text and ">generic</text>" in text
    assert "the devices against the fastest CPU build" in text
    # The fastest build is the device panel's host line, named in the panel's title, so
    # the line's end label stays short and the plot keeps its width.
    assert ">Jetson Orin Nano · cuda, host simd ×6</text>" in text
    assert ">host (simd" not in text
    assert "cpu simd ×6 · host" in text           # and a bar row of its own


def test_the_index_records_the_runtime_and_threads(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "s1", _cpu_result(64, "MTL5 native SIMD", 12, 1.0))
    row, = results_page.index_rows(results_page.load(str(tmp_path)))
    assert (row["runtime"], row["threads"]) == ("MTL5 native SIMD", 12)
    assert "k: 'runtime'" in results_page.DATA_TABLE_JS and "k: 'threads'" in results_page.DATA_TABLE_JS


def test_two_builds_of_one_kind_are_two_lines_and_one_legend_entry(tmp_path):
    # SIMD on 2 and on 6 cores, and on another machine on 8: three lines, each named at its
    # end, and one legend entry for the kind, not one per machine or per build.
    J, M = "nvidia_jetson_orin_nano_8gb", "apple_mac_mini_m2"
    for n in (64, 256, 1024):
        for hw, threads in ((J, 2), (J, 6), (M, 8)):
            _write(tmp_path, hw, "s1", _cpu_result(n, "MTL5 native SIMD", threads, 1.0 / threads, hw))
            _write(tmp_path, hw, "s1", _cpu_result(n, "MTL5 generic", None, 4.0, hw))
    text = _charts(results_page.load(str(tmp_path)))
    cpu_chart = text[text.index("the CPU builds"):]
    cpu_chart = cpu_chart[:cpu_chart.index("</svg>")]
    for name in ("simd ×2", "simd ×6", "simd ×8"):
        assert ">%s</text>" % name in cpu_chart
    assert cpu_chart.count(">MTL5 SIMD, several cores</text>") == 1
    assert cpu_chart.count(">MTL5 generic</text>") == 1
    assert cpu_chart.count('class="line l3"') == 3     # no line joins the 2- and 6-core points


def test_end_labels_fit_inside_their_panel():
    # A long end label ("host (openblas ×12)") widens the right margin: it ends inside
    # its panel, whose right edge is PANEL_W, in the right column as in the left.
    import re
    lat = {"p50_ms": 1.0}
    pts = [(n, lat, "t") for n in (64, 256, 1024)]
    panels = [("m%d" % i, "cuda", {"host": pts, "device": pts}, {"host": "host (openblas ×12)"})
              for i in range(2)]
    svg = charts.sweep_chart("t", "n", panels)
    for g in svg.split('<g transform="translate(')[1:]:
        for x, text in re.findall(r'<text x="([0-9.]+)" y="[0-9.]+">([^<]*)</text>', g):
            assert float(x) + len(text) * charts.FONT_W <= charts.PANEL_W, (x, text)



def _xue_result(n=512, hw="intel_core_i7_12700k", server="cpu", units=12, backend="cpu",
                space="host", busy=6.0, window=1.0, updates=1000, fmt="f32"):
    r = copy.deepcopy(RESULT)
    r["hardware_id"], r["variant"] = hw, fmt
    r["timestamp"] = "2026-12-13T10:%02d:%02dZ" % (n % 60, units % 60)
    c = r["conditions"]
    c["parameters"], c["backend"], c["memory_space"], c["test_iterations"] = {"n": n}, backend, space, updates
    work = 2.0 * n ** 3
    r["utilization"] = {"operator": "fma", "work_per_update": work, "server": server,
                        "server_units": units, "window_s": window, "busy_s": busy,
                        "utilization": busy / (window * units), "source": "process_cpu_time"}
    return r


def test_xue_is_work_over_time_busy_over_capacity_and_throughput_over_peak():
    r = _xue_result(n=512, busy=6.0, window=2.0, updates=1000)
    v = results_page.xue(r)
    x = 2.0 * 512 ** 3 * 1000 / 2.0 / 1e9          # 134.2 GFLOP/s
    assert abs(v["x"] - x) < 1e-9 and v["u"] == 0.25 and v["server"] == "cpu"
    peak, _ = peaks.peak("intel_core_i7_12700k", "cpu", "f32")
    assert abs(peak - (8 * 32 * 4.7 + 4 * 16 * 3.6)) < 0.05 and abs(v["e"] - x / peak) < 1e-12
    assert results_page.xue(RESULT) is None       # no utilization recorded


def test_an_unknown_peak_leaves_efficiency_out_but_keeps_x_and_u():
    r = _xue_result(hw="some_new_board", server="gpu", units=1, backend="vulkan",
                    space="device", busy=0.9)
    v = results_page.xue(r)
    assert v["e"] is None and v["peak"] is None and v["u"] == 0.9 and v["x"] > 0


def test_the_summary_reports_xue_at_the_nominal_size_only(tmp_path):
    for n in (256, 512, 1024):
        _write(tmp_path, "intel_core_i7_12700k", "s1", _xue_result(n=n))
    _write(tmp_path, "some_new_board", "s1",
           _xue_result(hw="some_new_board", server="gpu", units=1, backend="vulkan",
                       space="device", busy=0.9))
    results = results_page.load(str(tmp_path))
    pages = results_page.render_class(results_page.classes(results)[0], results)
    summary = pages["README.md"]
    assert "### f32" in summary and "At the nominal size, n = 512:" in summary
    rows = [l for l in summary.splitlines() if l.startswith("| i7-12700K") or l.startswith("| some_new_board")]
    xue_rows = [l for l in rows if "GFLOP" not in l and l.count("|") == 9]
    assert len(xue_rows) == 2                      # one row per run at n = 512, not three sizes
    new = next(l for l in xue_rows if "some_new_board" in l)
    assert "| 90% | — | — | — |" in new             # U; no E, no energy, no peak
    # The sweeps, a chart per kind of server: the CPU builds, then the devices.
    assert "X, U and E of the CPU builds, against n" in summary
    assert "X, U and E of the devices, against n" in summary
    assert "## Peak throughput" in summary and "not in the table" in summary
    assert "](latency.md)" in summary


def test_the_summary_says_so_when_no_result_records_its_utilization(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "s1", RESULT)
    results = results_page.load(str(tmp_path))
    summary = results_page.render_class(results_page.classes(results)[0], results)["README.md"]
    assert "No result records its utilization yet" in summary


def test_the_summary_sweeps_x_on_a_log_axis_and_u_and_e_on_a_linear_one(tmp_path):
    for n in (256, 512, 1024):
        _write(tmp_path, "intel_core_i7_12700k", "s1", _xue_result(n=n, busy=12.0 * n / 1024))
    results = results_page.load(str(tmp_path))
    summary = results_page.render_class(results_page.classes(results)[0], results)["README.md"]
    assert "X, U and E of the CPU builds, against n" in summary
    assert ">i7-12700K · generic</text>" in summary    # a panel per machine and build
    # The axis titles wear their lines' colors: GFLOP/s X's (1), U (2) and E (3) theirs.
    assert '<text class="axt t1" x="0" y="28">GFLOP/s</text>' in summary
    assert '<tspan class="t2">U</tspan>, <tspan class="t3">E</tspan></text>' in summary
    for n in "123":
        assert ".eaw-chart .t%s{fill:var(--t%s)}" % (n, n) in summary
    # As 11px text, 4.5:1 on the light surface: each hue darkened (the series colors
    # themselves have 4.1, 2.9 and 2.5); the dark theme's pass as they are.
    assert ".eaw-chart{--t1:#2376d3;--t2:#be5925;--t3:#00866c}" in summary
    assert ":root[data-theme='dark'] .eaw-chart{--t1:var(--c1);--t2:var(--c2);--t3:var(--c3)}" in summary
    for tick in (">0%<", ">25%<", ">50%<", ">75%<", ">100%<"):   # the right axis: linear quarters
        assert tick in summary
    assert "1%<" not in summary.replace(">100%<", "")           # no log percentage ticks
    assert 'class="nominal"' in summary                         # the nominal size, n = 512
    assert "U 25%" in summary or "U 25.0%" in summary          # 3 / 12 cores busy at n = 256
    for cls in ('class="line l1"', 'class="line l2 xu"', 'class="line l3 xe"'):
        assert cls in summary                      # X solid; U and E dashed, on the right axis


def test_u_and_e_sit_on_the_linear_axis_and_x_on_the_log_one():
    svg = charts.xue_sweep_chart("t", "k", [("m · b", [(1, 0.1, 0.5, 0.0, "a"), (2, 10.0, 1.0, 0.25, "b")])])
    top, h = charts.XP_TOP, charts.XPANEL_H - charts.XP_TOP - charts.XP_BOTTOM
    u = [float(y) for y in re.findall(r'class="s2 dot" cx="[0-9.]+" cy="([0-9.]+)"', svg)]
    e = [float(y) for y in re.findall(r'class="s3 dot" cx="[0-9.]+" cy="([0-9.]+)"', svg)]
    x = [float(y) for y in re.findall(r'class="s1 dot" cx="[0-9.]+" cy="([0-9.]+)"', svg)]
    assert u == pytest.approx([top + h / 2, top])           # 50%, 100%
    assert e == pytest.approx([top + h, top + 3 * h / 4])   # 0%, 25%
    assert x[0] - x[1] == pytest.approx(h / 2)              # 0.1 to 10: 2 of the axis' 4 decades (0.01 .. 100)
def test_the_index_carries_the_xue_columns(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "s1", _xue_result(busy=6.0))
    row, = results_page.index_rows(results_page.load(str(tmp_path)))
    assert row["server"] == "cpu" and row["utilization"] == 0.5 and row["efficiency"] > 0
    assert "gflops" in results_page.render_index_csv([row]).splitlines()[0]


@pytest.mark.parametrize("fmt", ["f16", "bf16"])
def test_a_half_format_run_has_no_peak_and_the_table_says_why(fmt):
    # The i7's f32 peak would give a half run an E against the wrong pipes.
    assert peaks.peak("intel_core_i7_12700k", "cpu", fmt) == (None, peaks.HALF_NO_PEAK)
    v = results_page.xue(_xue_result(fmt=fmt))
    assert v["e"] is None and v["peak"] is None and v["x"] > 0 and v["u"] is not None
    assert peaks.peak("some_new_board", "cpu", fmt) == (None, None)     # not in the table
    assert peaks.peak("intel_core_i7_12700k", "cpu", "f32")[0] > 0     # the others keep theirs


def test_every_peak_has_a_derivation():
    for hw, servers in peaks.PEAKS.items():
        for server, fmts in servers.items():
            for fmt, (gf, how) in fmts.items():
                assert how, (hw, server, fmt)
                assert gf is None or gf > 0


def test_a_jetson_peak_holds_only_for_its_power_mode():
    r = _xue_result(hw="nvidia_jetson_orin_nano_8gb", server="gpu", units=1, backend="cuda",
                    space="device", busy=0.8)
    r["conditions"]["power_mode"] = "25W"
    assert results_page.xue(r)["e"] is not None
    r["conditions"]["power_mode"] = "15W"      # other clocks: no peak, so no E, not a wrong one
    assert results_page.xue(r)["e"] is None
    assert peaks.peak("nvidia_jetson_orin_nano_8gb", "gpu", "f32") == (None, None)
    assert peaks.peak("intel_core_i7_12700k", "cpu", "f32")[0] > 0   # no modes: any run


def test_a_measured_gpu_peak_gives_the_ventuno_an_efficiency(tmp_path):
    # The Adreno 623's ALU count is unpublished; micro-benchmarks/vulkan-fma-peak
    # measured it on the Ventuno Q.
    _write(tmp_path, "arduino_ventuno_q", "s1",
           _xue_result(hw="arduino_ventuno_q", server="gpu", units=1, backend="vulkan",
                       space="device", busy=0.9))
    results = results_page.load(str(tmp_path))
    v = results_page.xue(results[0][1])
    assert v["peak"] == 348.3 and abs(v["e"] - v["x"] / 348.3) < 1e-12
    summary = results_page.render_class(results_page.classes(results)[0], results)["README.md"]
    assert "measured, micro-benchmarks/vulkan-fma-peak" in summary
    # The EVK has the same GPU on Qualcomm's driver: its own measured peak.
    assert peaks.peak("qualcomm_iq8275_evk", "gpu", "f32")[0] == 329.5


def test_an_accelerate_run_on_the_matrix_units_is_measured_against_their_peak():
    # The Mac's Accelerate gemm: 1363 GFLOP/s, on the AMX units. Against the cores'
    # NEON peak (604) it was E = 226%; against the matrix units' (1758), 78%.
    updates = round(1363e9 / (2.0 * 512 ** 3))     # in a 1 s window
    r = _xue_result(hw="apple_mac_mini_m2", server="matrix", units=2, busy=1.0,
                    updates=updates)
    v = results_page.xue(r)
    assert v["server"] == "matrix" and v["peak"] == 1758.2 and v["u"] == 0.5
    assert 0.77 < v["e"] < 0.78
    assert peaks.peak("apple_mac_mini_m2", "matrix", "f64")[0] == 440.2


def test_an_efficiency_above_100_percent_stops_the_pages(tmp_path, capsys):
    # The same run recorded on the cores' pipes, as before the matrix server: no
    # server passes its peak, so the pages are not generated.
    updates = round(1363e9 / (2.0 * 512 ** 3))
    _write(tmp_path, "apple_mac_mini_m2", "s1",
           _xue_result(hw="apple_mac_mini_m2", server="cpu", units=8, busy=1.0, updates=updates))
    results = results_page.load(str(tmp_path))
    over = results_page.impossible_efficiency(results)
    assert len(over) == 1 and "on cpu, whose peak is 603.6 (E 225.8%)" in over[0]
    pages = tmp_path / "pages"
    assert results_page.main(["--results", str(tmp_path), "--pages-dir", str(pages)]) == 1
    assert "E above 105%" in capsys.readouterr().err and not pages.exists()
    # On its own server the run is within its peak, and the pages are written.
    _write(tmp_path, "apple_mac_mini_m2", "s1",
           _xue_result(hw="apple_mac_mini_m2", server="matrix", units=2, busy=1.0,
                       updates=updates))
    for f in (tmp_path / "apple_mac_mini_m2" / "s1").glob("*.json"):
        if json.loads(f.read_text())["utilization"]["server"] == "cpu":
            f.unlink()
    assert results_page.impossible_efficiency(results_page.load(str(tmp_path))) == []


def test_a_run_just_above_a_measured_peak_warns_but_publishes(tmp_path, capsys):
    # A measured peak is a lower bound: a kernel 1% faster than the micro-benchmark
    # asks for the peak to be measured again, and does not stop the pages.
    updates = round(1.01 * 1758.2e9 / (2.0 * 512 ** 3))
    _write(tmp_path, "apple_mac_mini_m2", "s1",
           _xue_result(hw="apple_mac_mini_m2", server="matrix", units=2, busy=1.0,
                       updates=updates))
    results = results_page.load(str(tmp_path))
    assert results_page.impossible_efficiency(results) == []
    assert len(results_page.peak_exceeded(results)) == 1
    pages = tmp_path / "pages"
    assert results_page.main(["--results", str(tmp_path), "--pages-dir", str(pages)]) == 0
    err = capsys.readouterr().err
    assert "warning: E above 100%, within 5%: measure the peak again" in err
    assert (pages / "gemm" / "README.md").exists()
    # 6% above it is no longer noise: the pages stop.
    _write(tmp_path, "apple_mac_mini_m2", "s1",
           _xue_result(hw="apple_mac_mini_m2", server="matrix", units=2, busy=1.0,
                       updates=round(1.06 * 1758.2e9 / (2.0 * 512 ** 3))))
    assert results_page.main(["--results", str(tmp_path), "--pages-dir", str(pages)]) == 1


def test_the_energy_page_charts_energy_with_the_monitors_scope(tmp_path):
    for n in (256, 512, 1024):
        r = _xue_result(n=n)
        r["power"] = {"mean_watts": 40.0, "peak_watts": 50.0, "idle_watts": 4.0,
                      "energy_per_inference_mj": 3.5 * n / 512, "source": "rapl", "scope": "package",
                      "rail": None, "idle_subtracted": True}
        _write(tmp_path, "intel_core_i7_12700k", "s1", r)
        _write(tmp_path, "some_new_board", "s1",
               _xue_result(n=n, hw="some_new_board", server="gpu", units=1, backend="vulkan",
                           space="device", busy=0.9))
    results = results_page.load(str(tmp_path))
    pages = results_page.render_class(results_page.classes(results)[0], results)
    energy, summary = pages["energy.md"], pages["README.md"]
    assert "gemm, n = 512, f32: energy per update" in energy
    assert "energy of the CPU builds, against n" in energy
    assert ">i7-12700K (package)</text>" in energy        # the monitor's scope, in the panel
    assert "energy 3.5 mJ" in energy                       # the nominal bar's tooltip
    assert "some_new_board: no power monitor was read there" in energy
    row = next(l for l in summary.splitlines() if l.startswith("| i7-12700K"))
    assert "| 3.5 |" in row                                # the summary table's energy column


def _powered(r, mj, idle_subtracted=True):
    r["power"] = {"mean_watts": 5.0, "peak_watts": 6.0, "idle_watts": 5.0 if idle_subtracted else None,
                  "energy_per_inference_mj": mj, "source": "ina232", "scope": "board",
                  "rail": None, "idle_subtracted": idle_subtracted}
    return r


def test_a_reading_at_or_below_idle_is_a_reading_and_one_without_idle_is_not_above_idle(tmp_path):
    _write(tmp_path, "arduino_ventuno_q", "s1", _powered(_xue_result(hw="arduino_ventuno_q", units=8), -0.25))
    _write(tmp_path, "intel_core_i7_12700k", "s1", _powered(_xue_result(), 7.0, idle_subtracted=False))
    results = results_page.load(str(tmp_path))
    pages = results_page.render_class(results_page.classes(results)[0], results)
    energy, summary = pages["energy.md"], pages["README.md"]
    assert "no power monitor was read" not in energy and "every machine has one" in energy
    ventuno = next(l for l in summary.splitlines() if l.startswith("| Ventuno Q"))
    i7 = next(l for l in summary.splitlines() if l.startswith("| i7-12700K"))
    assert "| -0.25 |" in ventuno                  # in the table, though no log axis can draw it
    assert "| 7 |" not in i7 and i7.count("| — |") >= 1   # not idle-subtracted: not "above idle"
    # Readings exist, but at one size and none drawable: the page says why there is no chart.
    assert "the readings are neither at the nominal size" not in energy
    assert "No energy chart yet: every reading is at or below idle" in energy


def test_the_energy_page_says_why_readings_give_no_chart(tmp_path):
    _write(tmp_path, "arduino_ventuno_q", "s1",
           _powered(_xue_result(n=128, hw="arduino_ventuno_q", units=8), 2.0))
    results = results_page.load(str(tmp_path))
    energy = results_page.render_class(results_page.classes(results)[0], results)["energy.md"]
    assert "No energy chart yet: the readings are neither at the nominal size" in energy


def test_the_energy_charts_use_the_newest_run_and_count_sizes_over_drawable_readings(tmp_path):
    hw = "arduino_ventuno_q"
    old = _powered(_xue_result(hw=hw, units=8), 9.0)
    new = _powered(_xue_result(hw=hw, units=8), -0.5)
    new["timestamp"] = "2026-12-14T00:00:00Z"
    _write(tmp_path, hw, "s1", old)
    _write(tmp_path, hw, "s2", new)                   # the newest run at n = 512 reads below idle
    for n in (256, 1024):                             # other sizes, without a reading
        _write(tmp_path, hw, "s1", _xue_result(n=n, hw=hw, units=8))
    results = results_page.load(str(tmp_path))
    energy = results_page.render_class(results_page.classes(results)[0], results)["energy.md"]
    assert "energy 9 mJ" not in energy                # no stale bar from the older run
    assert "energy of the CPU builds" not in energy   # one size with a reading: no sweep


def test_the_host_line_is_the_least_energy_build_over_the_sizes_both_have():
    pt = lambda k, mj: (k, {"energy_mj": mj}, "")
    builds = {"simd": [pt(1, 1.0), pt(2, 2.0)],
              "blas": [pt(1, 0.5), pt(2, 1.0), pt(512, 1000.0)]}   # blas: less at 1 and 2
    assert results_page._least_energy(builds) == "blas"


def test_the_sweep_gate_and_the_no_chart_message_follow_the_newest_runs(tmp_path):
    hw = "arduino_ventuno_q"
    for n in (128, 256, 1024):                        # older readings at three sizes ...
        _write(tmp_path, hw, "s1", _powered(_xue_result(n=n, hw=hw, units=8), 4.0))
    for n in (256, 1024):                             # ... newer ones at or below idle at two
        _write(tmp_path, hw, "s2", _powered(_xue_result(n=n, hw=hw, units=8), -0.1))
    results = results_page.load(str(tmp_path))
    energy = results_page.render_class(results_page.classes(results)[0], results)["energy.md"]
    assert "energy of the CPU builds" not in energy   # one size left to draw: no sweep
    assert "readings are neither at the nominal size" in energy


def test_readings_at_or_below_idle_point_to_the_data_page(tmp_path):
    hw = "arduino_ventuno_q"
    _write(tmp_path, hw, "s1", _powered(_xue_result(n=512, hw=hw, units=8), 9.0))
    _write(tmp_path, hw, "s2", _powered(_xue_result(n=512, hw=hw, units=8), -0.5))
    results = results_page.load(str(tmp_path))
    energy = results_page.render_class(results_page.classes(results)[0], results)["energy.md"]
    assert "every reading is at or below idle" in energy   # the older 9 mJ is not shown
    assert "the [data page](../data/README.md) lists them" in energy


def test_the_summary_says_why_utilization_at_one_other_size_makes_no_chart(tmp_path):
    _write(tmp_path, "intel_core_i7_12700k", "s1", _xue_result(n=128))
    results = results_page.load(str(tmp_path))
    summary = results_page.render_class(results_page.classes(results)[0], results)["README.md"]
    assert "neither at the nominal size (n = 512) nor over three sizes" in summary
    assert "No result records its utilization" not in summary


def test_the_percentage_axis_stays_0_to_100_and_an_off_range_nominal_is_not_promised():
    svg = charts.xue_sweep_chart("t", "n", [("m · b", [(1024, 5.0, 1.00005, 1.02, "u over"),
                                                     (2048, 6.0, 0.5, 0.2, "b")])], nominal=512)
    top = charts.XP_TOP
    assert ">125%<" not in svg and ">100%<" in svg
    u = [float(y) for y in re.findall(r'class="s2 dot" cx="[0-9.]+" cy="([0-9.]+)"', svg)]
    assert u[0] == pytest.approx(top)                   # 100.005% drawn at 100%
    assert "u over" in svg                              # the tooltip keeps the point
    assert 'class="nominal"' not in svg                 # n = 512 is not on this chart ...
    assert "the nominal size, n = 512, is outside these sizes" in svg   # ... and it says so


def _msckf(features, window, how, fmt="f64", p50=2.0):
    r = _xue_result(n=features * window, fmt=fmt)
    r["model_id"] = "msckf"
    r["conditions"]["parameters"] = {"features": features, "window": window, "eliminate": how}
    r["latency"] = {"mean_ms": p50, "p50_ms": p50, "p99_ms": p50 * 1.1, "max_ms": p50 * 1.2}
    r["timestamp"] = "2026-12-14T10:%02d:%02dZ" % (features % 60, window)
    return _powered(r, 10.0 * features)


def test_the_main_formats_precede_the_half_formats_on_each_page(tmp_path):
    for fmt in ("bf16", "f16", "f32", "f64"):
        for features in (25, 50, 100):
            _write(tmp_path, "intel_core_i7_12700k", "s1", _msckf(features, 10, "qr", fmt))
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    pages = results_page.render_class(cls, results)
    formats = ["f32", "f64", "bf16", "f16"]
    headings = [line[4:] for line in pages["README.md"].splitlines() if line.startswith("### ")]
    assert headings == formats * 2  # the features and window slices
    for page in ("latency.md", "energy.md"):
        # Read the chart titles: the introduction can mention f32 before any chart.
        for params in ("features = 100, window = 10", "window = 10"):
            pattern = r'aria-label="msckf, qr, %s, (\w+)[:"]' % params
            assert re.findall(pattern, pages[page]) == formats, (page, params)


def test_a_workload_with_two_size_parameters_is_drawn_in_slices_one_per_sweep(tmp_path):
    for how in ("qr", "schur"):
        for L in (25, 50, 100, 200, 800):
            _write(tmp_path, "intel_core_i7_12700k", "s1", _msckf(L, 10, how))
        for W in (5, 20, 40):
            _write(tmp_path, "intel_core_i7_12700k", "s1", _msckf(100, W, how))
    _write(tmp_path, "intel_core_i7_12700k", "s1", _msckf(50, 20, "qr", p50=7.77))   # in no slice
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    pages = results_page.render_class(cls, results)
    summary, latency, energy = pages["README.md"], pages["latency.md"], pages["energy.md"]
    heads = [l for l in latency.splitlines() if l.startswith("## msckf")]
    assert heads == ["## msckf, qr, features = 100", "## msckf, qr, window = 10",
                     "## msckf, schur, features = 100", "## msckf, schur, window = 10"]
    # each slice sweeps its one parameter, the point (100, 10) in both
    assert "msckf, qr, window = 10, f64: latency against features" in latency
    assert "msckf, schur, features = 100, f64: latency against window" in latency
    assert "the 50 ms budget of a 20 Hz camera frame" in latency
    # the summary's XUE sweeps, with each slice's nominal value marked
    assert "against features (log scale); dashed vertical: the nominal size, features = 100" in summary
    assert "against window (log scale); dashed vertical: the nominal size, window = 10" in summary
    assert "features = 100 and window = 10" in summary   # the page's nominal size
    # bar charts at the chosen sizes of each slice's parameter
    assert "\n### features = 25\n" in latency and "\n### window = 40\n" in latency
    assert "\n### features = 50\n" not in latency
    # energy at the nominal point, per slice
    assert "msckf, qr, window = 10, features = 100, f64: energy per update" in energy
    # the result outside every slice is on the data page, not in a chart
    assert '"window": 20' not in summary
    drawn = [r for slice_ in results_page._by_workload(cls, results).values()
             for rows in slice_.values() for _, r in rows]
    assert len(drawn) == 2 * (5 + 3 + 1)   # each sweep's points, (100, 10) in both
    assert all(r["latency"]["p50_ms"] != 7.77 for r in drawn)
    assert "7.77" not in latency
    assert sum(1 for row in results_page.index_rows(results)
               if row["parameters"] == {"features": 50, "window": 20, "eliminate": "qr"}) == 1


def test_a_slice_name_gives_its_workload_and_nominal_without_rendering_first():
    # derived from SLICES alone, not from state left by an earlier render
    assert results_page._base("msckf, schur, window = 10") == "msckf"
    assert results_page._nominal("msckf, schur, window = 10") == ("features", 100)
    assert results_page._nominal("msckf, qr, features = 100") == ("window", 10)
    assert results_page._base("msckf, qr, window = 7") == "msckf, qr, window = 7"   # no such sweep
    assert results_page._nominal("eskf") == ("landmarks", 32)
    assert results_page._nominal_text("msckf") == "features = 100 and window = 10"


def test_a_class_with_no_result_in_a_slice_says_so_on_each_page(tmp_path):
    # energy is recorded, so the energy page must not blame missing readings
    _write(tmp_path, "intel_core_i7_12700k", "s1", _msckf(50, 20, "qr"))
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    pages = results_page.render_class(cls, results)
    for name in ("README.md", "latency.md", "energy.md"):
        assert "no result is in a slice these pages draw" in pages[name], name
        assert "features swept at window = 10 and window swept at features = 100" in pages[name]
        assert "<svg" not in pages[name].split("</style>", 1)[-1], name
    assert "has an energy reading" not in pages["energy.md"]


def test_a_single_populated_slice_keeps_its_heading(tmp_path):
    for L in (25, 50, 200, 400):   # not 100: (100, 10) is in the window sweep too
        _write(tmp_path, "intel_core_i7_12700k", "s1", _msckf(L, 10, "qr"))
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    assert list(results_page._by_workload(cls, results)) == ["msckf, qr, window = 10"]
    pages = results_page.render_class(cls, results)
    for name in ("README.md", "latency.md", "energy.md"):
        assert "\n## msckf, qr, window = 10\n" in pages[name], name
    assert "\n### features = 25\n" in pages["latency.md"]   # bars one level below


def test_the_documentation_map_links_every_class_page_in_sidebar_order():
    # docs-kit orders a folder's sidebar by the links in its row of docs/README.md;
    # a page left out falls after them, alphabetically (Energy, Latency, Summary).
    root = os.path.join(os.path.dirname(__file__), "..", "docs")
    with open(os.path.join(root, "README.md")) as f:
        row = next(line for line in f if line.startswith("| [results/]"))
    links = re.findall(r"\]\(results/([^)#\s]+)\)", row)
    results_dir = os.path.join(root, "results")
    classes = sorted(d for d in os.listdir(results_dir)
                     if os.path.isdir(os.path.join(results_dir, d)) and d != "data")
    assert classes, results_dir
    for cls in classes:
        for page in results_page.CLASS_PAGES:
            assert os.path.exists(os.path.join(results_dir, cls, page)), f"{cls}/{page}"
    data = links.index("data/README.md")
    for cls in classes:
        want = [f"{cls}/{p}" for p in results_page.CLASS_PAGES]
        assert [x for x in links if x in want] == want, cls
        assert all(links.index(x) < data for x in want), cls


def _mtt(targets, batch, p50=1.0):
    r = _xue_result(n=targets)
    r["model_id"] = "mtt"
    r["conditions"]["parameters"] = {"targets": targets, "batch": batch}
    r["latency"] = {"mean_ms": p50, "p50_ms": p50, "p99_ms": p50 * 1.1, "max_ms": p50 * 1.2}
    r["timestamp"] = "2026-12-15T10:%02d:%02dZ" % (targets % 60, len(batch))
    return r


def test_a_split_with_nothing_fixed_names_its_slices_by_the_split_alone(tmp_path):
    for batch in ("loop", "stacked"):
        for n in (4, 32, 256):
            _write(tmp_path, "intel_core_i7_12700k", "s1", _mtt(n, batch))
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    assert cls["name"] == "mtt" and cls["title"] == "Multi-target tracking"
    assert sorted(results_page._by_workload(cls, results)) == ["mtt, loop", "mtt, stacked"]
    assert results_page._slice_info("mtt, stacked") == ("mtt", "targets", 32)
    assert results_page._nominal("mtt, loop") == ("targets", 32)
    pages = results_page.render_class(cls, results)
    for name in ("README.md", "latency.md"):
        assert "\n## mtt, loop\n" in pages[name] and "\n## mtt, stacked\n" in pages[name], name
    assert "targets = 32" in pages["README.md"]
ISR = results_page.PIPELINES[0]


def _only(pipe, keys):
    """The pipeline with only the stages in keys measured: the mechanics tests below were
    written for those, and another stage would change every total they check."""
    p = copy.deepcopy(pipe)
    for s in p["stages"]:
        if s["key"] not in keys and s.get("workload"):
            for k in ("workload", "params", "class", "short", "admissible", "admissible_text"):
                s.pop(k, None)
            s["status"] = "not measured yet"
    return p


def _two_stage(pipe):
    return _only(pipe, ("imu", "vio"))


ISR2 = _two_stage(ISR)
# The four stages measured before detection and mapping (issue #98).
ISR4 = _only(ISR, ("imu", "vio", "track", "control"))


def _stage(workload, params, p50, mean=None, hw="nvidia_jetson_orin_nano_8gb", backend="cpu",
           space="host", fmt="f32", mj=None, units=6):
    r = _xue_result(hw=hw, backend=backend, space=space, fmt=fmt, units=units,
                    server="cpu" if backend == "cpu" else "gpu")
    r["model_id"] = workload
    r["conditions"]["parameters"] = dict(params)
    if backend == "cpu":   # its own build per thread count, so each is a configuration
        r["conditions"]["runtime_version"], r["conditions"]["threads"] = "MTL5 over openblas", units
    r["latency"] = {"mean_ms": mean or p50, "p50_ms": p50, "p99_ms": p50 * 1.1, "max_ms": p50 * 1.5}
    return _powered(r, mj) if mj is not None else r


def _imu(p50, **kw):
    return _stage("eskf", {"landmarks": 32}, p50, **kw)


def _vio(p50, how="qr", **kw):
    return _stage("msckf", {"features": 100, "window": 10, "eliminate": how}, p50, **kw)


def _track(p50, batch="stacked", **kw):
    return _stage("mtt", {"targets": 32, "batch": batch}, p50, **kw)


def _control(p50, method="riccati", **kw):
    return _stage("mpc", {"horizon": 20, "method": method}, p50, **kw)


SMOLVLM_IMAGE = {"model": "smolvlm-256m-mmproj", "d_model": 768, "heads": 12, "ffn": 3072,
                 "layers": 12, "seq": 1024, "image_size": 512, "patch_size": 16}


def _detect(p50, **kw):
    return _stage("encoder", SMOLVLM_IMAGE, p50, **kw)


def _map(p50, factor="supernodal", **kw):
    kw.setdefault("fmt", "f64")
    return _stage("posegraph", {"poses": 5000, "factor": factor}, p50, **kw)


def _isr_pages(tmp_path, pipe=ISR2):
    results = results_page.load(str(tmp_path))
    return results, results_page.render_pipeline(pipe, results)


def _glance(summary, machine, place):
    return next(l for l in summary.splitlines() if l.startswith("| %s | %s |" % (machine, place)))


def test_the_isr_pipeline_composes_each_placement_from_its_stages_fastest_runs(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    _write(tmp_path, jet, "s1", _imu(0.3, mean=0.4))                       # CPU: 0.4 ms x 200 Hz = 80 ms/s
    _write(tmp_path, jet, "s1", _imu(0.9, units=1))                        # a slower CPU build
    _write(tmp_path, jet, "s1", _imu(6.0, backend="cuda", space="device"))  # misses 5 ms
    _write(tmp_path, jet, "s1", _vio(3.0))                                 # CPU: 3 ms x 20 Hz = 60 ms/s
    _write(tmp_path, jet, "s1", _vio(2.0, backend="cuda", space="device"))  # the device wins VIO
    _write(tmp_path, jet, "s1", _stage("eskf", {"landmarks": 8}, 0.01))    # not the stage's size
    results, pages = _isr_pages(tmp_path)
    summary = pages["README.md"]
    assert _glance(summary, "Jetson Orin Nano", "CPU").startswith("| Jetson Orin Nano | CPU | 140 ms | none |")
    assert _glance(summary, "Jetson Orin Nano", "device").startswith(
        "| Jetson Orin Nano | device | 1240 ms | IMU |")
    # Best per stage: the IMU on the CPU, the VIO on the device.
    assert _glance(summary, "Jetson Orin Nano", "best per stage").startswith(
        "| Jetson Orin Nano | best per stage | 120 ms | none |")
    # The stages not measured are listed, and add nothing.
    for name in ("Detection", "Multi-target tracking", "Mapping and loop closure", "Control"):
        assert "| %s |" % name in summary and "not measured yet" in summary
    assert "measured stages only (IMU, VIO)" in summary
    latency = pages["latency.md"]
    assert "| device | IMU | cuda · device, f32 | 6 | 6.6 (misses) |" in latency
    assert "<svg" in latency and "misses: IMU" in latency


def test_the_vio_stage_never_flies_schur_in_f32(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    _write(tmp_path, jet, "s1", _imu(0.3))
    _write(tmp_path, jet, "s1", _vio(1.0, how="schur", fmt="f32"))    # fastest, but it can fail
    _write(tmp_path, jet, "s1", _vio(2.5, how="schur", fmt="f64"))
    _write(tmp_path, jet, "s1", _vio(3.0, how="qr", fmt="f32"))
    _, pages = _isr_pages(tmp_path)
    assert "| CPU | VIO | cpu openblas ×6 · host, f64, schur | 2.5 |" in pages["latency.md"]
    assert "f32, schur" not in pages["latency.md"]


@pytest.mark.parametrize("fmt", ["f16", "bf16"])
def test_the_pipeline_composes_no_half_format_run(tmp_path, fmt):
    jet = "nvidia_jetson_orin_nano_8gb"
    _write(tmp_path, jet, "s1", _imu(0.3))
    _write(tmp_path, jet, "s1", _vio(3.0))
    _write(tmp_path, jet, "s1", _imu(0.1, fmt=fmt, units=1))   # faster, but in a half format
    _, pages = _isr_pages(tmp_path)
    assert "| CPU | IMU | cpu openblas ×6 · host, f32 | 0.3 |" in pages["latency.md"]
    assert ", %s" % fmt not in pages["latency.md"]


def test_the_isr_power_is_each_stages_least_energy_times_its_rate(tmp_path):
    jet, evk = "nvidia_jetson_orin_nano_8gb", "qualcomm_iq8275_evk"
    _write(tmp_path, jet, "s1", _imu(0.3, mj=0.5))                         # 0.5 mJ x 200 Hz = 0.1 W
    _write(tmp_path, jet, "s1", _imu(0.2, mj=0.8, units=1))                # faster, but more energy
    _write(tmp_path, jet, "s1", _vio(3.0, mj=-0.1))                        # at or below idle: 0 W
    _write(tmp_path, jet, "s1", _imu(6.0, backend="cuda", space="device", mj=4.0))   # 0.8 W, misses
    _write(tmp_path, jet, "s1", _vio(9.0, backend="cuda", space="device", mj=10.0))  # 0.2 W
    _write(tmp_path, evk, "s1", _imu(0.2, hw=evk, units=8))                # no monitor
    _write(tmp_path, evk, "s1", _vio(3.0, hw=evk, units=8))
    _, pages = _isr_pages(tmp_path)
    summary, energy = pages["README.md"], pages["energy.md"]
    assert _glance(summary, "Jetson Orin Nano", "CPU").endswith("| 0.1 W (board) |")
    assert _glance(summary, "Jetson Orin Nano", "device").endswith(
        "| 1 W (board), not reachable: IMU misses its deadline; the stages need 1380 ms a second "
        "of the device |")
    assert _glance(summary, "IQ-8275 EVK", "CPU").endswith("| — |")
    assert "No power monitor was read on IQ-8275 EVK" in summary
    assert "No power monitor was read on IQ-8275 EVK" in energy
    assert "| CPU | IMU | cpu openblas ×6 · host, f32 | 0.5 mJ | 200 Hz | 0.1 W |" in energy
    assert "| CPU | VIO | cpu openblas ×6 · host, f32, qr | -0.1 mJ | 20 Hz | 0 W |" in energy
    assert "| CPU | IMU | cpu openblas · host, f32 |" in pages["latency.md"]   # the faster build


def test_the_pipeline_pages_and_overview_entry_come_with_a_stages_results(tmp_path):
    pages_dir, index_dir = tmp_path / "pages", tmp_path / "index"
    _write(tmp_path / "r", "intel_core_i7_12700k", "s1", RESULT)          # gemm only
    results = results_page.load(str(tmp_path / "r"))
    files = results_page.outputs(results, str(pages_dir), str(index_dir))
    assert not any(os.sep + "isr" + os.sep in p for p in files)
    assert "## Pipelines" not in results_page.render_overview(results)
    # An ESKF result, but not at the stage's size: the pages, and no stage measured.
    _write(tmp_path / "r", "intel_core_i7_12700k", "s1", _stage("eskf", {"landmarks": 8}, 0.1, hw="intel_core_i7_12700k", units=12))
    overview = results_page.render_overview(results_page.load(str(tmp_path / "r")))
    assert "Measured so far: none of its 6 stages yet." in overview
    _write(tmp_path / "r", "intel_core_i7_12700k", "s1", _imu(0.1, hw="intel_core_i7_12700k", units=12))
    results = results_page.load(str(tmp_path / "r"))
    files = results_page.outputs(results, str(pages_dir), str(index_dir))
    for name in results_page.CLASS_PAGES:
        assert str(pages_dir / "isr" / name) in files
    overview = results_page.render_overview(results)
    assert "[Pipeline: ISR drone](isr/README.md)" in overview and "Measured so far: 1 of its 6 stages (IMU)." in overview
    # Only the IMU stage has a run, so no machine has a run of every measured stage, and
    # the VIO stage links no msckf page, which is not generated.
    summary = files[str(pages_dir / "isr" / "README.md")]
    assert "No machine has a run of every measured stage yet." in summary
    assert "no msckf result at this size yet" in summary and "../msckf/" not in summary
    assert "no mtt result at this size yet" in summary and "../mtt/" not in summary
    assert "so it waits for VIO, Detect, Track, Map, Control." in summary
    assert "measured: [eskf](../eskf/README.md)" in summary


def test_a_workload_named_like_a_pipeline_gets_another_page_name(tmp_path):
    r = copy.deepcopy(RESULT)
    r["model_id"] = "isr"
    _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    cls, = results_page.classes(results_page.load(str(tmp_path)))
    assert cls["name"] != "isr"


def test_a_machine_with_energy_for_some_stages_is_not_said_to_have_no_monitor(tmp_path):
    jet, evk = "nvidia_jetson_orin_nano_8gb", "qualcomm_iq8275_evk"
    _write(tmp_path, jet, "s1", _imu(0.3, mj=0.5))
    _write(tmp_path, jet, "s1", _vio(3.0))                       # no reading
    _write(tmp_path, evk, "s1", _imu(0.2, hw=evk, units=8))
    _write(tmp_path, evk, "s1", _vio(3.0, hw=evk, units=8))
    _, pages = _isr_pages(tmp_path)
    for page in ("README.md", "energy.md"):
        text = pages[page]
        assert "No power monitor was read on IQ-8275 EVK, so" in text, page
        assert "Jetson Orin Nano has no energy reading of VIO:" in text, page
        assert "No power monitor was read on IQ-8275 EVK, Jetson" not in text, page


def test_a_run_without_a_p99_is_not_a_latency_pick_and_breaks_no_page(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    no_p99 = _imu(0.1, units=1, mj=0.2)
    no_p99["latency"]["p99_ms"] = no_p99["latency"]["max_ms"] = None
    _write(tmp_path, jet, "s1", no_p99)                         # fastest, least energy, no p99
    _write(tmp_path, jet, "s1", _imu(0.3, mj=0.5))
    _write(tmp_path, jet, "s1", _vio(3.0, mj=1.0))
    _, pages = _isr_pages(tmp_path)
    assert "| CPU | IMU | cpu openblas ×6 · host, f32 | 0.3 |" in pages["latency.md"]
    # Nor an energy pick, though its energy is the least: whether it keeps the rate is unknown.
    assert "| CPU | IMU | cpu openblas ×6 · host, f32 | 0.5 mJ |" in pages["energy.md"]
    assert "cpu openblas · host" not in pages["energy.md"]


def test_numbers_just_under_a_thousand_print_without_an_exponent():
    for f in (results_page._fmt_num, results_page._fmt_x, results_page._fmt_mj):
        assert f(999.6) == "1000" and f(999.4) == "999" and f(12.34) == "12.3", f


def test_the_summary_lists_a_placement_only_the_energy_view_composes(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    _write(tmp_path, jet, "s1", _imu(0.3, mj=0.5))                                  # CPU: fastest, least energy
    _write(tmp_path, jet, "s1", _imu(1.0, backend="cuda", space="device", mj=5.0))
    _write(tmp_path, jet, "s1", _vio(3.0, mj=10.0))                                 # CPU: fastest
    _write(tmp_path, jet, "s1", _vio(9.0, backend="cuda", space="device", mj=2.0))  # device: least energy
    _, pages = _isr_pages(tmp_path)
    row = _glance(pages["README.md"], "Jetson Orin Nano", "best per stage")
    # 0.5 mJ x 200 Hz + 2 mJ x 20 Hz = 0.14 W; no latency row composes this placement.
    assert row == "| Jetson Orin Nano | best per stage | — | — | 0.14 W (board) |"


def test_every_measured_stage_has_its_own_validated_colour():
    # The stacked charts give each measured stage a fixed slot of the palette set that
    # charts.py validated in the stages' order; a stage without one fails every page.
    slots = results_page.STAGE_SLOT
    assert len(set(slots.values())) == len(slots) and 5 not in slots.values()   # 5: the ceiling
    for p in results_page.PIPELINES:
        stages = [s["key"] for s in p["stages"] if s.get("workload")]
        assert all(k in slots for k in stages), "%s: %s" % (p["name"], stages)
        assert len(stages) == len(set(stages)) and all(s.get("rate") for s in p["stages"]), p["name"]
        _, phases = results_page._phases(p)
        assert [n for _, _, n in phases] == [slots[k] for k in stages]
    with pytest.raises(ValueError, match="lidar have no validated chart colour"):
        results_page._phases({"name": "x", "stages": [{"key": "lidar", "workload": "icp"}]})


def test_the_chart_css_defines_every_stage_slot():
    css = charts.style_block()
    for n in set(results_page.STAGE_SLOT.values()):
        assert ".eaw-chart .s%d{fill:var(--c%d)}" % (n, n) in css, n


def test_a_reading_on_a_run_without_a_p99_is_reported_as_the_p99_it_lacks(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    no_p99 = _imu(0.1, units=1, mj=0.2)
    no_p99["latency"]["p99_ms"] = None
    _write(tmp_path, jet, "s1", no_p99)                  # the IMU's only reading, no p99
    _write(tmp_path, jet, "s1", _imu(0.3))               # a p99, no reading
    _write(tmp_path, jet, "s1", _vio(3.0, mj=1.0))
    _, pages = _isr_pages(tmp_path)
    for page in ("README.md", "energy.md"):
        assert ("Jetson Orin Nano has no p99 on the runs with an energy reading of IMU:"
                in pages[page]), page
        assert "no energy reading of" not in pages[page], page
    assert ("No machine has, for every measured stage, a run with an energy reading, a p50 and a "
            "p99 yet.") in pages["energy.md"]
    assert "with a power reading, a p50 and a p99" in pages["energy.md"]


def test_a_reading_on_a_run_without_a_p50_is_reported_as_the_p50_it_lacks(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    no_p50 = _imu(0.1, units=1, mj=0.2)
    no_p50["latency"]["p50_ms"] = None
    _write(tmp_path, jet, "s1", no_p50)                  # the IMU's only reading: a p99, no p50
    _write(tmp_path, jet, "s1", _vio(3.0, mj=1.0))
    _, pages = _isr_pages(tmp_path)
    for page in ("README.md", "energy.md"):
        assert "Jetson Orin Nano has no p50 on the runs with an energy reading of IMU:" in pages[page], page
        assert "no p99" not in pages[page], page


def test_power_is_not_reachable_when_the_stages_overload_one_executor(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    # Each stage within its deadline, but 200 x 4 + 20 x 40 = 1600 ms a second of the CPU.
    _write(tmp_path, jet, "s1", _stage("eskf", {"landmarks": 32}, 4.0, mj=1.0))
    _write(tmp_path, jet, "s1", _stage("msckf", {"features": 100, "window": 10, "eliminate": "qr"},
                                       40.0, mj=1.0))
    _, pages = _isr_pages(tmp_path)
    assert _glance(pages["README.md"], "Jetson Orin Nano", "CPU").endswith(
        "| 0.22 W (board), not reachable: the stages need 1600 ms a second of the CPU |")
    assert "not reachable" in pages["energy.md"]
    # 200 x 1 + 20 x 10 = 400 ms a second: reachable.
    other = tmp_path / "b"
    _write(other, jet, "s1", _stage("eskf", {"landmarks": 32}, 1.0, mj=1.0))
    _write(other, jet, "s1", _stage("msckf", {"features": 100, "window": 10, "eliminate": "qr"},
                                    10.0, mj=1.0))
    _, pages = _isr_pages(other)
    assert _glance(pages["README.md"], "Jetson Orin Nano", "CPU").endswith("| 0.22 W (board) |")


def test_a_reading_without_an_idle_baseline_is_not_called_a_missing_monitor(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    _write(tmp_path, jet, "s1", _powered(_imu(0.3), 0.5, idle_subtracted=False))
    _write(tmp_path, jet, "s1", _powered(_vio(3.0), 1.0, idle_subtracted=False))
    _, pages = _isr_pages(tmp_path)
    for page in ("README.md", "energy.md"):
        assert "No power monitor was read on Jetson" not in pages[page], page
        assert ("Jetson Orin Nano has no idle baseline under the readings of IMU, VIO, so no energy "
                "above idle") in pages[page], page


def test_the_isr_pipeline_measures_tracking_and_control(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    assert [s["key"] for s in ISR["stages"] if s.get("workload")] == [
        "imu", "vio", "detect", "track", "map", "control"]
    _write(tmp_path, jet, "s1", _imu(0.3, mean=0.4))                  # 0.4 ms x 200 Hz = 80 ms/s
    _write(tmp_path, jet, "s1", _vio(3.0))                            # 3 ms x 20 Hz = 60 ms/s
    _write(tmp_path, jet, "s1", _track(2.0, batch="loop"))
    _write(tmp_path, jet, "s1", _track(1.0, batch="stacked"))         # the faster batching: 20 ms/s
    _write(tmp_path, jet, "s1", _stage("mtt", {"targets": 64, "batch": "stacked"}, 0.1))  # not its size
    _write(tmp_path, jet, "s1", _control(0.9, method="condensed"))
    _write(tmp_path, jet, "s1", _control(0.5))                        # the faster method: 50 ms/s
    _write(tmp_path, jet, "s1", _stage("mpc", {"horizon": 50, "method": "riccati"}, 0.1))  # not its size
    _, pages = _isr_pages(tmp_path, ISR4)
    summary = pages["README.md"]
    assert _glance(summary, "Jetson Orin Nano", "CPU").startswith("| Jetson Orin Nano | CPU | 210 ms | none |")
    assert "measured stages only (IMU, VIO, Track, Control)" in summary
    assert "| CPU | Track | cpu openblas ×6 · host, f32, stacked | 1 |" in pages["latency.md"]
    assert "| CPU | Control | cpu openblas ×6 · host, f32, riccati | 0.5 |" in pages["latency.md"]
    # Without a tracking run, or without a control run, no placement composes.
    for missing in ("track", "control"):
        other = tmp_path / missing
        for key, r in (("imu", _imu(0.3)), ("vio", _vio(3.0)), ("track", _track(1.0)),
                       ("control", _control(0.5))):
            if key != missing:
                _write(other, jet, "s1", r)
        _, pages = _isr_pages(other, ISR4)
        assert "No machine has a run of every measured stage yet." in pages["README.md"], missing


def _six_stages(tmp_path, jet="nvidia_jetson_orin_nano_8gb"):
    """Every ISR stage on the CPU, and all but the pose graph on the GPU too (issue #98)."""
    runs = {
        ("imu", "cpu"): _imu(0.3), ("imu", "device"): _imu(0.4, backend="cuda", space="device"),
        ("vio", "cpu"): _vio(3.0), ("vio", "device"): _vio(2.0, backend="cuda", space="device"),
        ("detect", "cpu"): _detect(2000.0),                                   # host
        ("detect", "device"): _detect(400.0, backend="cuda", space="shared"),  # the GPU path
        ("track", "cpu"): _track(1.0), ("track", "device"): _track(0.5, backend="cuda", space="device"),
        ("map", "cpu"): _map(50.0),                                            # CPU only
        ("control", "cpu"): _control(0.5),
        ("control", "device"): _control(0.4, backend="cuda", space="device"),
    }
    for (key, where), r in runs.items():
        r["id"] = "%s/%s" % (key, where)
        _write(tmp_path, jet, "s1", r)
    return results_page.load(str(tmp_path))


def test_the_device_placement_keeps_a_cpu_only_stage_on_the_cpu_and_says_so(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    results = _six_stages(tmp_path)
    composed = dict(results_page._composed(ISR, results, "latency")[jet])
    assert {k: r["id"] for k, r in composed["device"].items()} == {
        "imu": "imu/device", "vio": "vio/device", "detect": "detect/device",
        "track": "track/device", "map": "map/cpu", "control": "control/device"}
    # Best per stage takes the faster of the shared GPU run and the host run.
    assert composed["best per stage"]["detect"]["id"] == "detect/device"
    recs = {(r["placement"], r["picked_by"]): r for r in results_page.pipeline_records(ISR, results)}
    dev = recs[("device", "latency")]
    assert dev["cpu_fallback"] == ["map"] and dev["not_measured"] == []
    assert [s["placement"] for s in dev["stages"]] == ["device"] * 4 + ["cpu", "device"]
    assert "cpu_fallback" not in recs[("cpu", "latency")]
    # Its busy time splits by executor: the pose graph's 50 ms a second is the CPU's.
    assert dev["compute_ms_per_s"]["cpu"] == pytest.approx(50.0)
    # Without any device run there is no device placement, only the CPU one.
    cpu_only = tmp_path / "cpu"
    for r in (_imu(0.3), _vio(3.0), _detect(2000.0), _track(1.0), _map(50.0), _control(0.5)):
        _write(cpu_only, jet, "s1", r)
    places = [p for p, _ in results_page._composed(ISR, results_page.load(str(cpu_only)), "latency")[jet]]
    assert places == ["CPU"]


def test_a_device_run_without_energy_is_no_cpu_fallback_in_the_energy_view(tmp_path):
    # The energy view picks only runs with a reading: a stage whose device run has none
    # has no device energy placement, rather than one with that stage on the CPU.
    jet = "nvidia_jetson_orin_nano_8gb"
    runs = [_imu(0.3, mj=1.0), _imu(0.4, backend="cuda", space="device", mj=0.5),
            _vio(3.0, mj=2.0), _vio(2.0, backend="cuda", space="device", mj=3.0),
            _detect(2000.0, mj=900.0), _detect(400.0, backend="cuda", space="shared"),  # no reading
            _track(1.0, mj=1.0), _track(0.5, backend="cuda", space="device", mj=1.0),
            _map(50.0, mj=40.0),
            _control(0.5, mj=1.0), _control(0.4, backend="cuda", space="device", mj=1.0)]
    for i, r in enumerate(runs):
        r["id"] = "run%d" % i
        _write(tmp_path, jet, "s1", r)
    results = results_page.load(str(tmp_path))
    assert "device" not in dict(results_page._composed(ISR, results, "energy")[jet])
    dev = dict(results_page._composed(ISR, results, "latency")[jet])["device"]
    assert dev["detect"]["conditions"]["memory_space"] == "shared" and dev["map"]["id"] == "run8"
    recs = {(r["placement"], r["picked_by"]) for r in results_page.pipeline_records(ISR, results)}
    assert ("device", "latency") in recs and ("device", "energy") not in recs


def test_detection_flies_f32_only_and_never_a_ceiling(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    _six_stages(tmp_path)
    _write(tmp_path, jet, "s1", _detect(100.0, fmt="q4_k"))                 # faster, quantized
    ceiling = _detect(10.0, backend="cuda", space="device")
    ceiling["conditions"]["parameters"]["part"] = "gemms"                    # the products alone
    _write(tmp_path, jet, "s1", ceiling)
    picked = [r["id"] for r in results_page._stage_runs(ISR["stages"][2], results_page.load(str(tmp_path)))]
    assert sorted(picked) == ["detect/cpu", "detect/device"]


def test_the_summary_shows_detection_across_its_rate_range(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    _six_stages(tmp_path)
    base = _stage("encoder", {"d_model": 384, "heads": 6, "ffn": 1536, "layers": 1, "seq": 197}, 2.0)
    _write(tmp_path, jet, "s1", base)
    _, pages = _isr_pages(tmp_path, ISR)
    summary = pages["README.md"]
    assert "## Detection across its rate range" in summary
    assert "SigLIP-based" in summary and "without a detection head" in summary
    stage = next(l for l in summary.splitlines() if "SmolVLM-256M image encoder (the stage)" in l)
    # Its fastest f32 run, the shared GPU one: 400 ms, 4000 ms a second at 10 Hz.
    assert "| cuda · shared, f32 | 400 ms | 440 ms | 4000 ms (over 1000) |" in stage
    assert stage.endswith("| below 10 Hz | below 10 Hz |")
    vit_s = next(l for l in summary.splitlines() if "ViT-S/16 size, the baseline" in l)
    # One block measured: 2 ms; 12 blocks at 10 Hz need 240 ms a second, and a p99 of
    # 2.2 x 12 = 26.4 ms holds 37.9 Hz, 11.4 Hz in the 30% share.
    assert "| 2 ms | 2.2 ms | 240 ms | 480 ms | 720 ms | 37.9 Hz (12 blocks, estimated) | 11.4 Hz (12 blocks, estimated) |" in vit_s
    assert "the scaling experiment" not in summary    # no run at that size: no row


def test_the_latency_page_draws_the_other_stages_again_without_detection(tmp_path):
    _six_stages(tmp_path)
    _, pages = _isr_pages(tmp_path, ISR)
    lat = pages["latency.md"]
    assert "### Without Detect" in lat
    rest = lat[lat.index("### Without Detect"):lat.index("## Latency per stage")]
    assert "Detect (30 Hz)" not in rest and "Map (1 Hz)" in rest
    # The CPU placement without detection: 60 + 60 + 20 + 50 + 50 ms a second.
    assert ">240 ms</text>" in rest
    # Without a heavy stage measured, one chart only.
    _, pages = _isr_pages(tmp_path, ISR4)
    assert "### Without" not in pages["latency.md"]


def test_a_machine_without_every_stage_says_why_it_has_no_placement(tmp_path):
    # The Ventuno Q's microcontroller has no VIO run (issue #79): its pages said only that
    # it had no power, with no row to say it of.
    jet, mcu = "nvidia_jetson_orin_nano_8gb", "arduino_ventuno_q_mcu"
    for r in (_imu(0.3), _vio(3.0), _track(1.0), _control(0.5)):
        _write(tmp_path, jet, "s1", r)
    for r in (_imu(94.0, hw=mcu, units=1), _track(10.6, hw=mcu, units=1),
              _control(17.9, hw=mcu, units=1)):
        _write(tmp_path, mcu, "s1", r)
    _, pages = _isr_pages(tmp_path, ISR4)
    note = ("Ventuno Q MCU has no placement here: it has runs of IMU, Track and Control at the "
            "stages' sizes, but none of VIO.")
    for page in ("README.md", "latency.md", "energy.md"):
        assert note in pages[page], page
        assert "Ventuno Q MCU has no power here" not in pages[page], page
    assert not any(l.startswith("| Ventuno Q MCU |") for l in pages["README.md"].splitlines())
    # With no machine composed, the latency page still names what each one lacks.
    shutil.rmtree(tmp_path / jet)
    _, pages = _isr_pages(tmp_path, ISR4)
    assert "No machine has a run of every measured stage yet." in pages["latency.md"]
    assert note in pages["latency.md"]


# The pipeline views as embodied-ai-schemas records (PipelineResult, 0.60.0)


def test_the_isr_view_matches_the_catalogs_isr_pipeline():
    assert ISR["schema_id"] == "isr_quadrotor"
    assert results_page.schema_mismatches(ISR) == []


@pytest.mark.parametrize("change, want", [
    (lambda p: p["stages"][0].update(rate=100), "imu: rate 100 Hz, the catalog's 200.0 Hz"),
    (lambda p: p["stages"][2].update(rate=20), "detect: rate 20 Hz, the catalog's 30.0 Hz"),
    (lambda p: p["stages"][2].update(rate_range=(10, 20)), "detect: rate range (10, 20) Hz, the catalog's (10.0, 30.0) Hz"),
    (lambda p: p["stages"][1]["params"].update(window=5), "vio: parameters"),
    (lambda p: p["stages"][5].update(size="MPC step, horizon 40"), "control: size 'MPC step, horizon 40'"),
    (lambda p: p["stages"][4].update(name="Mapping"), "map: name 'Mapping', the catalog's"),
    (lambda p: p["stages"][3].update(workload="jpdaf"), "track: workload jpdaf, the catalog's mtt"),
    (lambda p: p["stages"].pop(), "stages imu, vio, detect, track, map, the catalog's"),
    (lambda p: p.update(schema_id="scout"), "no pipeline 'scout'"),
])
def test_a_view_that_drifts_from_the_catalog_is_named(change, want):
    p = copy.deepcopy(ISR)
    change(p)
    bad = results_page.schema_mismatches(p)
    assert len(bad) == 1 and want in bad[0], bad
    two = results_page.schema_mismatches(_two_stage(ISR))   # the rest: the catalog only
    assert two == ["%s: not measured here, measured in the catalog" % k
                   for k in ("detect", "track", "map", "control")]


def test_main_fails_when_a_view_drifts_from_the_catalog(tmp_path, monkeypatch, capsys):
    p = copy.deepcopy(ISR)
    p["stages"][0]["rate"] = 400
    monkeypatch.setattr(results_page, "PIPELINES", [p])
    res = tmp_path / "results"
    _write(res, "nvidia_jetson_orin_nano_8gb", "s1", _imu(0.3))
    assert results_page.main(["--results", str(res), "--pages-dir", str(tmp_path / "p")]) == 1
    assert "does not match embodied-ai-schemas' 'isr_quadrotor'" in capsys.readouterr().err


def test_the_isr_records_carry_each_placement_and_agree_with_the_pages(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    runs = {
        ("imu", "cpu"): _imu(0.3, mean=0.4, mj=1.0),                        # 80 ms/s, 0.2 W
        ("imu", "device"): _imu(6.0, backend="cuda", space="device", mj=0.5),  # misses 5 ms
        ("vio", "cpu"): _vio(3.0, mj=20.0),                                  # 60 ms/s, 0.4 W
        ("vio", "device"): _vio(2.0, backend="cuda", space="device", mj=30.0),
        ("track", "cpu"): _track(1.0, mj=5.0),                               # 20 ms/s, 0.1 W
        ("track", "device"): _track(0.5, backend="cuda", space="device", mj=8.0),
        ("control", "cpu"): _control(0.5, mj=2.0),                          # 50 ms/s, 0.2 W
        ("control", "device"): _control(0.4, method="condensed", backend="cuda", space="device",
                                        mj=3.0),
    }
    for (key, where), r in runs.items():
        r["id"] = "%s/%s" % (key, where)   # distinct, so each stage's run can be told apart
        _write(tmp_path, jet, "s1", r)
    results = results_page.load(str(tmp_path))
    recs = {(r["placement"], r["picked_by"]): r for r in results_page.pipeline_records(ISR4, results)}
    assert set(recs) == {(p, by) for p in ("cpu", "device", "best_per_stage")
                         for by in ("latency", "energy")}
    cpu = recs[("cpu", "latency")]
    assert cpu["id"] == "isr_quadrotor/%s/composed/cpu/latency" % jet
    assert cpu["not_measured"] == ["detect", "map"]
    assert [s["key"] for s in cpu["stages"]] == ["imu", "vio", "track", "control"]
    assert cpu["stages"][1]["parameters"]["eliminate"] == "qr"      # the run's, beyond the size
    assert [s["result_ids"] for s in cpu["stages"]] == [["imu/cpu"], ["vio/cpu"], ["track/cpu"],
                                                        ["control/cpu"]]
    assert cpu["stages"][3]["parameters"]["method"] == "riccati"
    # Best per stage by latency: the IMU on the CPU, VIO, tracking and control on the
    # device; by energy, each stage on its least-energy run (device IMU, the rest CPU).
    assert [s["result_ids"][0] for s in recs[("best_per_stage", "latency")]["stages"]] == [
        "imu/cpu", "vio/device", "track/device", "control/device"]
    assert [s["result_ids"][0] for s in recs[("best_per_stage", "energy")]["stages"]] == [
        "imu/device", "vio/cpu", "track/cpu", "control/cpu"]
    assert cpu["compute_ms_per_s"] == {"cpu": pytest.approx(210.0)}
    assert cpu["power_w"] == pytest.approx(0.9)
    assert cpu["stages"][0]["power_scope"] == "board" and cpu["keeps_rates"] is True
    # The device placement misses the IMU's deadline: the pages call it not reachable.
    dev = recs[("device", "latency")]
    assert dev["keeps_rates"] is False and dev["stages"][0]["meets_deadline"] is False
    # Every record agrees with the pages' rule for a reachable placement.
    for by in ("latency", "energy"):
        for place, runs in results_page._composed(ISR4, results, by)[jet]:
            rec = recs[(results_page.PLACEMENTS[place], by)]
            reachable = results_page._unreachable(results_page._measured(ISR4), runs) is None
            assert rec["keeps_rates"] is reachable
            assert rec["timestamp"] == max(r["timestamp"] for r in runs.values())


def test_the_records_are_written_beside_the_index_and_checked(tmp_path):
    res, page = tmp_path / "results", tmp_path / "pages"
    jet = "nvidia_jetson_orin_nano_8gb"
    for r in (_imu(0.3), _vio(3.0), _detect(400.0), _track(1.0), _map(50.0), _control(0.5)):
        _write(res, jet, "s1", r)
    assert results_page.main(["--results", str(res), "--pages-dir", str(page)]) == 0
    out = res / "pipelines" / "isr_quadrotor.json"
    from embodied_schemas import PipelineResult
    recs = [PipelineResult.model_validate(r) for r in json.loads(out.read_text())]
    # No energy readings: the latency pick only, with no power.
    assert [(r.placement.value, r.picked_by.value) for r in recs] == [("cpu", "latency")]
    assert recs[0].power_w is None
    assert "results/pipelines/isr_quadrotor.json" in (page / "isr" / "README.md").read_text()
    out.write_text("[]\n")
    assert results_page.main(["--check", "--results", str(res), "--pages-dir", str(page)]) == 1


def test_a_pipeline_record_no_view_writes_is_stale_and_removed(tmp_path, capsys):
    res, page = tmp_path / "results", tmp_path / "pages"
    _write(res, "intel_core_i7_12700k", "s1", dict(RESULT))   # gemm only: no pipeline stage
    old = res / "pipelines" / "isr_quadrotor.json"
    old.parent.mkdir(parents=True)
    old.write_text("[]\n")
    assert results_page.main(["--check", "--results", str(res), "--pages-dir", str(page)]) == 1
    assert "pipelines/isr_quadrotor.json" in capsys.readouterr().err
    assert results_page.main(["--results", str(res), "--pages-dir", str(page)]) == 0
    assert not old.exists()


# --- the clock setting (conditions.clocks) -----------------------------------------

def _freq(folder, low, high, lo, hi):
    folder.mkdir(parents=True)
    (folder / low).write_text("%d\n" % lo)
    (folder / high).write_text("%d\n" % hi)


def _sysfs(tmp_path, cpus, gpu=None, gpu_node="17000000.gpu"):
    cpu, dev = tmp_path / "cpu", tmp_path / "devfreq"
    for i, (lo, hi) in enumerate(cpus):
        _freq(cpu / ("cpu%d" % i) / "cpufreq", "scaling_min_freq", "scaling_max_freq", lo, hi)
    (cpu / "cpufreq").mkdir(parents=True, exist_ok=True)     # sysfs's policy folder: not a CPU
    dev.mkdir()
    _freq(dev / "15340000.vic", "min_freq", "max_freq", 1, 2)   # not a GPU: never read
    if gpu:
        _freq(dev / gpu_node, "min_freq", "max_freq", *gpu)
    return str(cpu), str(dev)


@pytest.mark.parametrize("cpus, gpu, want", [
    ([(1344, 1344)] * 6, (918, 918), "fixed"),            # as jetson_clocks leaves an Orin Nano
    ([(729, 1344)] * 6, (306, 918), "dvfs"),              # its governors
    ([(1344, 1344)] * 5 + [(729, 1344)], (918, 918), "dvfs"),   # one CPU still scaled
    ([(1344, 1344)] * 6, (306, 918), "dvfs"),             # the GPU still scaled
    ([(800, 4900)] * 4, None, "dvfs"),                    # a machine without a GPU devfreq
    ([(1344, 1344)] * 6, (0, 0), "dvfs"),                 # the GPU's limits unset: it can scale
])
def test_the_clocks_are_fixed_only_when_every_floor_is_its_ceiling(tmp_path, cpus, gpu, want):
    assert run.clocks(*_sysfs(tmp_path, cpus, gpu)) == want


@pytest.mark.parametrize("node", ["17000000.ga10b", "17000000.gv11b", "3d00000.gpu"])
def test_a_scaled_gpu_under_its_older_names_is_dvfs(tmp_path, node):
    # the CPUs pinned, the GPU still scaled: never "fixed" because its node was missed
    assert run.clocks(*_sysfs(tmp_path, [(1344, 1344)] * 6, (306, 918), node)) == "dvfs"
    assert run._is_gpu(node) and not run._is_gpu("15340000.vic")


def test_a_folder_that_cannot_be_listed_records_no_clocks(tmp_path, monkeypatch):
    cpu, dev = _sysfs(tmp_path, [(1344, 1344)] * 6, (918, 918))
    real = os.listdir

    def refuse(path):
        if path == dev:
            raise PermissionError(path)
        return real(path)
    monkeypatch.setattr(run.os, "listdir", refuse)
    assert run.clocks(cpu, dev) is None


def test_an_unreadable_active_domain_records_no_clocks(tmp_path):
    cpu, dev = _sysfs(tmp_path, [(1344, 1344)] * 6, (306, 918))
    os.remove(os.path.join(dev, "17000000.gpu", "max_freq"))      # the GPU: scaled, unreadable
    assert run.clocks(cpu, dev) is None
    cpu, dev = _sysfs(tmp_path / "b", [(1344, 1344)] * 6, (918, 918))
    os.remove(os.path.join(cpu, "cpu5", "cpufreq", "scaling_max_freq"))
    assert run.clocks(cpu, dev) is None


def test_an_offline_cpu_is_skipped(tmp_path):
    cpu, dev = _sysfs(tmp_path, [(1344, 1344)] * 5 + [(729, 1344)], (918, 918))
    with open(os.path.join(cpu, "cpu5", "online"), "w") as f:
        f.write("0\n")
    assert run.clocks(cpu, dev) == "fixed"


def test_no_cpufreq_records_no_clocks(tmp_path):
    assert run.clocks(str(tmp_path / "none"), str(tmp_path / "none")) is None


def _fixed(r):
    r = copy.deepcopy(r)
    r["conditions"]["clocks"] = "fixed"
    r["timestamp"] = "2026-12-17T12:00:00Z"
    return r


def test_a_fixed_clock_run_is_its_own_machine():
    jet = "nvidia_jetson_orin_nano_8gb"
    r = dict(RESULT, hardware_id=jet)
    assert results_page._machine(r) == jet
    assert results_page._machine(_fixed(r)) == jet + "+fixed-clocks"
    assert results_page.machine_name(jet + "+fixed-clocks") == "Jetson Orin Nano (fixed clocks)"
    assert results_page.machine_name(jet) == "Jetson Orin Nano"
    assert results_page._hardware(jet + "+fixed-clocks") == jet


def test_a_fixed_clock_run_never_replaces_the_governors_run(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    old = _imu(0.3)
    _write(tmp_path, jet, "s1", old)
    new = _fixed(old)
    new["id"] = "imu/fixed"
    _write(tmp_path, jet, "s2", new)
    results = results_page.load(str(tmp_path))
    picked = results_page._stage_runs(ISR["stages"][0], results)
    assert sorted(results_page._machine(r) for r in picked) == [jet, jet + "+fixed-clocks"]


def test_a_fixed_clock_record_names_its_clocks_and_keeps_the_catalog_id(tmp_path):
    jet = "nvidia_jetson_orin_nano_8gb"
    for r in (_imu(0.3), _vio(3.0), _detect(400.0), _track(1.0), _map(50.0), _control(0.5)):
        r["conditions"]["power_mode"] = "25W"
        _write(tmp_path, jet, "s1", r)
        f = _fixed(r)
        f["id"] = r["id"] + "/fixed"
        _write(tmp_path, jet, "s2", f)
    recs = results_page.pipeline_records(ISR, results_page.load(str(tmp_path)))
    cpu = {r["id"]: r for r in recs if r["placement"] == "cpu" and r["picked_by"] == "latency"}
    base = "isr_quadrotor/%s/composed/cpu/latency" % jet
    fixed = "isr_quadrotor/%s/fixed-clocks/composed/cpu/latency" % jet
    assert set(cpu) == {base, fixed}
    assert cpu[fixed]["hardware_id"] == cpu[base]["hardware_id"] == jet
    assert cpu[fixed]["clocks"] == "fixed" and "clocks" not in cpu[base]   # not recorded
    assert cpu[fixed]["power_mode"] == cpu[base]["power_mode"] == "25W"
    assert all(s["result_ids"][0].endswith("/fixed") for s in cpu[fixed]["stages"])


def test_a_record_of_runs_at_different_clocks_names_none(tmp_path):
    runs = {"imu": {"conditions": {"clocks": "dvfs"}}, "vio": {"conditions": {"clocks": None}}}
    assert results_page._shared(runs, "clocks") is None
    runs["vio"]["conditions"]["clocks"] = "dvfs"
    assert results_page._shared(runs, "clocks") == "dvfs"


def _encoder(d, heads, seq, p50=1.0):
    r = copy.deepcopy(RESULT)
    r["model_id"] = "encoder"
    r["variant"] = "f32"
    r["conditions"]["parameters"] = {"d_model": d, "heads": heads, "ffn": 4 * d, "layers": 1, "seq": seq}
    r["latency"] = {"mean_ms": p50, "p50_ms": p50, "p99_ms": p50 * 1.1, "max_ms": p50 * 1.2}
    r["timestamp"] = "2026-12-19T10:%02d:%02dZ" % (d % 60, seq % 60)
    return r


def test_the_encoder_is_drawn_as_one_sweep_over_seq_per_model_shape(tmp_path):
    for d, h in ((256, 4), (768, 12)):
        for n in (64, 128, 197):
            _write(tmp_path, "intel_core_i7_12700k", "s1", _encoder(d, h, n, p50=d * n / 1e4))
    _write(tmp_path, "intel_core_i7_12700k", "s1", _encoder(256, 8, 197))   # not a sweep shape
    for n in (64, 128, 197):   # nor d_model 384 with d_model 256's heads and FFN
        r = _encoder(384, 4, n)
        r["conditions"]["parameters"]["ffn"] = 1024
        _write(tmp_path, "intel_core_i7_12700k", "s1", r)
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    by = results_page._by_workload(cls, results)
    names = ["encoder, d_model = 256, ffn = 1024, heads = 4, layers = 1",
             "encoder, d_model = 768, ffn = 3072, heads = 12, layers = 1"]
    assert sorted(by) == names
    for name in names:
        assert results_page._sweep_param(by[name]) == "seq"
        assert results_page._nominal(name) == ("seq", 197)
    text = _charts(results)
    for name in names:
        assert name + ", f32: latency against seq" in text


def _decoder(d, heads, ffn, context, p50=1.0, kv_heads=None, vocab=1024, variant="f32", kv_cache="f16"):
    r = copy.deepcopy(RESULT)
    r["model_id"] = "decoder"
    r["variant"] = variant
    r["conditions"]["parameters"] = {"d_model": d, "heads": heads, "kv_heads": kv_heads or heads, "ffn": ffn,
                                     "layers": 1, "vocab": vocab, "context": context, "kv_cache": kv_cache}
    r["latency"] = {"mean_ms": p50, "p50_ms": p50, "p99_ms": p50 * 1.1, "max_ms": p50 * 1.2}
    r["timestamp"] = "2026-12-19T11:%02d:%02dZ" % (d % 60, context % 60)
    return r


def test_the_decoder_is_drawn_as_one_sweep_over_context_per_model_shape(tmp_path):
    for n in (64, 256, 512):
        _write(tmp_path, "intel_core_i7_12700k", "s1", _decoder(384, 6, 1024, n, p50=n / 100))
        _write(tmp_path, "intel_core_i7_12700k", "s1", _decoder(384, 6, 1024, n, kv_heads=2))  # GQA: no sweep
        _write(tmp_path, "intel_core_i7_12700k", "s1", _decoder(384, 6, 1024, n, vocab=32000))  # nor this
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    assert cls["title"] == "Transformer: decoder step"
    by = results_page._by_workload(cls, results)
    name = "decoder, f16, d_model = 384, ffn = 1024, heads = 6, kv_heads = 6, layers = 1, vocab = 1024"
    assert list(by) == [name]
    assert results_page._sweep_param(by[name]) == "context"
    assert results_page._nominal(name) == ("context", 256)
    assert name + ", f32: latency against context" in _charts(results)


def test_each_scheme_of_the_decoder_and_each_kv_cache_format_has_its_own_charts(tmp_path):
    variants = ("f32", "q4_k", "q4_k (q5_0 fallback)", "attn q4_k, ffn f32, embd f32")
    for n in (64, 256, 512):
        for v in variants:
            _write(tmp_path, "intel_core_i7_12700k", "s1", _decoder(384, 6, 1024, n, variant=v))
        _write(tmp_path, "intel_core_i7_12700k", "s1", _decoder(384, 6, 1024, n, kv_cache="q8_0"))
    results = results_page.load(str(tmp_path))
    by = results_page._by_workload(results_page.classes(results)[0], results)
    shape = "d_model = 384, ffn = 1024, heads = 6, kv_heads = 6, layers = 1, vocab = 1024"
    assert sorted(by) == ["decoder, f16, " + shape, "decoder, q8_0, " + shape]
    charts = _charts(results)
    for v in variants:
        assert "decoder, f16, %s, %s: latency against context" % (shape, v) in charts
    assert "decoder, q8_0, %s, f32: latency against context" % shape in charts


def test_a_result_without_its_split_parameter_is_in_no_slice():
    params = {"d_model": 384, "heads": 6, "kv_heads": 6, "ffn": 1024, "layers": 1, "vocab": 1024, "context": 256}
    assert results_page._slices("decoder", params) == []
    name, key, nominal = results_page._slices("decoder", dict(params, kv_cache="f16"))[0]
    assert results_page._slice_info(name) == ("decoder", key, nominal) == ("decoder", "context", 256)


def _released(model_id, model, variant, rel, cos, p50, key, value, kl=None):
    r = (_decoder(576, 9, 1536, value, p50=p50, kv_heads=3, vocab=49280, variant=variant) if model_id == "decoder"
         else _encoder(768, 12, value, p50=p50))
    r["variant"] = variant
    r["conditions"]["parameters"].update(layers=30 if model_id == "decoder" else 12, model=model)
    r["precision"] = {"number_format": variant, "reference_format": "f32", "max_rel_error": rel,
                      "max_abs_error": rel, "norm": "normwise", "cosine_similarity": cos}
    if kl is not None:
        r["precision"]["kl_divergence"] = kl
    r["timestamp"] = "2026-12-19T12:%02d:%02dZ" % (len(variant), value % 60)
    return r


def test_a_released_models_schemes_are_one_slice_with_a_precision_table(tmp_path):
    m = "intel_core_i7_12700k"
    for variant, rel, cos, kl in (("f32", 0.0, 1.0, 0.0), ("q8_0", 0.014, 0.9999, 0.009),
                                  ("q4_k (q5_0 fallback)", 0.09, 0.996, 0.29)):
        for n in (64, 256, 512):
            _write(tmp_path, m, "s1", _released("decoder", "smolvlm-256m", variant, rel, cos, n / 10, "context", n, kl))
        _write(tmp_path, m, "s1", _released("encoder", "smolvlm-256m-mmproj", variant, rel, cos, 8000.0, "seq", 1024))
    results = results_page.load(str(tmp_path))
    cls = {c["workloads"][0]: c for c in results_page.classes(results)}
    dec = results_page._by_workload(cls["decoder"], results)
    assert sorted(dec) == ["decoder, f16, model = smolvlm-256m"]   # not a synthetic shape's
    assert results_page._nominal("decoder, f16, model = smolvlm-256m") == ("context", 256)
    enc = results_page._by_workload(cls["encoder"], results)
    assert sorted(enc) == ["encoder, model = smolvlm-256m-mmproj"]
    text = results_page.render_summary(cls["decoder"], results)
    rows = [l for l in text.splitlines() if l.startswith("| ") and "smolvlm" not in l and " | f32 |" in l
            or " | q8_0 |" in l or "fallback" in l]
    schemes = [l.split(" | ")[2] for l in rows if l.count(" | ") == 9]
    assert schemes == ["f32", "q8_0", "q4_k (q5_0 fallback)"], rows    # in order of bits, at context 256
    q4 = next(l for l in rows if "fallback" in l and l.count(" | ") == 9)
    assert "| 25.6 |" in q4 and "| 0.09 |" in q4 and "| 0.996000 |" in q4 and "| 0.29 | f32 |" in q4, q4
    etext = results_page.render_summary(cls["encoder"], results)
    erow = next(l for l in etext.splitlines() if " | q8_0 | " in l and l.count(" | ") == 9)
    assert erow.endswith("| — | f32 |"), erow      # an encoder has no KL
    for name in (*dec, *enc):
        assert results_page._released_slice(name)
    assert not results_page._released_slice("encoder, d_model = 256, ffn = 1024, heads = 4, layers = 1")
    # A synthetic decoder is in no table of schemes.
    assert results_page.render_schemes("decoder, f16, d_model = 256, ffn = 768, heads = 4, kv_heads = 4, "
                                       "layers = 1, vocab = 1024", {}) == []


def test_a_schemes_runs_against_two_references_are_two_rows(tmp_path):
    m = "intel_core_i7_12700k"
    f32 = _released("decoder", "smolvlm-256m", "q8_0", 0.014, 0.9999, 1.0, "context", 256, 0.009)
    f64 = copy.deepcopy(f32)
    f64["precision"].update(reference_format="f64", max_rel_error=0.01)
    f64["timestamp"] = "2026-12-19T13:00:00Z"   # newer: it must not hide the F32 row
    for r in (f32, f64):
        _write(tmp_path, m, "s1", r)
    results = results_page.load(str(tmp_path))
    cls = {c["workloads"][0]: c for c in results_page.classes(results)}
    rows = [l for l in results_page.render_summary(cls["decoder"], results).splitlines()
            if " | q8_0 | " in l and l.count(" | ") == 9]
    assert [l.rsplit(" | ", 1)[1] for l in rows] == ["f32 |", "f64 |"], rows


def test_a_schemes_table_is_in_order_of_bits_q6_k_after_q8_0(tmp_path):
    m = "intel_core_i7_12700k"
    for v in ("q4_0", "q6_k (q8_0 fallback)", "q8_0", "f32", "q5_0"):
        _write(tmp_path, m, "s1", _released("decoder", "smolvlm-256m", v, 0.01, 0.999, 1.0, "context", 256, 0.01))
    results = results_page.load(str(tmp_path))
    cls = {c["workloads"][0]: c for c in results_page.classes(results)}
    rows = [l for l in results_page.render_summary(cls["decoder"], results).splitlines()
            if l.startswith("| ") and l.count(" | ") == 9 and "Scheme" not in l]
    assert [l.split(" | ")[2] for l in rows] == ["f32", "q8_0", "q6_k (q8_0 fallback)", "q5_0", "q4_0"], rows


def test_machine_conditions_fill_only_what_the_workload_left_out(monkeypatch):
    monkeypatch.setattr(run, "os_version", lambda: "Ubuntu 24.04")
    monkeypatch.setattr(run, "cpu_governor", lambda: "schedutil")
    monkeypatch.setattr(run, "jetson_power_mode", lambda: None)
    monkeypatch.setattr(run, "clocks", lambda: "dvfs")
    host = {"conditions": {"backend": "cpu"}}
    run.add_machine_conditions(host)
    assert host["conditions"] == {"backend": "cpu", "os_version": "Ubuntu 24.04",
                                  "cpu_governor": "schedutil", "power_mode": None, "clocks": "dvfs"}
    # A workload on another processor (the MCU) states its own, None included.
    mcu = {"conditions": {"os_version": "Zephyr", "cpu_governor": None, "power_mode": None,
                          "clocks": None}}
    run.add_machine_conditions(mcu, power_mode="25W", clock_policy="fixed")
    assert mcu["conditions"] == {"os_version": "Zephyr", "cpu_governor": None, "power_mode": None,
                                 "clocks": None}


def test_the_mcu_says_why_it_has_no_power(tmp_path):
    """Issue 79: the MCU's results carry no power, and the pages say why instead of
    "no power monitor was read there"."""
    _write(tmp_path, "arduino_ventuno_q_mcu", "s1", _xue_result(hw="arduino_ventuno_q_mcu", units=1))
    _write(tmp_path, "some_new_board", "s1", _xue_result(hw="some_new_board", units=1))
    results = results_page.load(str(tmp_path))
    energy = results_page.render_class(results_page.classes(results)[0], results)["energy.md"]
    assert "some_new_board: no power monitor was read there" in energy
    assert "Ventuno Q MCU: the board's only power monitor, the INA232" in energy
    assert "Ventuno Q MCU: no power monitor" not in energy
    assert "They have no energy charts" in energy


def test_the_mcu_peak_is_one_fma_a_clock_and_f64_has_none():
    gf, how = peaks.peak("arduino_ventuno_q_mcu", "cpu", "f32")
    assert gf == 0.5 and "cortex-m33" in how
    gf, how = peaks.peak("arduino_ventuno_q_mcu", "cpu", "f64")
    assert gf is None and "software" in how
    assert peaks.peak("intel_core_i7_12700k", "cpu", "f64")[0] == 716.8   # unchanged


def _posegraph(poses, factor, p50=100.0):
    r = _xue_result(n=poses)
    r["model_id"] = "posegraph"
    r["conditions"]["parameters"] = {"poses": poses, "factor": factor}
    r["latency"] = {"mean_ms": p50, "p50_ms": p50, "p99_ms": p50 * 1.1, "max_ms": p50 * 1.2}
    r["timestamp"] = "2026-12-21T10:%02d:%02dZ" % (poses % 60, len(factor))
    return r


def test_the_pose_graph_is_drawn_in_one_slice_per_factorization_against_a_10_hz_budget(tmp_path):
    for factor in ("supernodal", "simplicial", "cholmod"):
        for n in (1000, 5000, 10000):
            _write(tmp_path, "intel_core_i7_12700k", "s1", _posegraph(n, factor))
    results = results_page.load(str(tmp_path))
    cls, = results_page.classes(results)
    assert cls["name"] == "posegraph" and cls["title"] == "SLAM back end: pose-graph solve"
    assert sorted(results_page._by_workload(cls, results)) == [
        "posegraph, cholmod", "posegraph, simplicial", "posegraph, supernodal"]
    assert results_page._slice_info("posegraph, supernodal") == ("posegraph", "poses", 5000)
    pages = results_page.render_class(cls, results)
    for name in ("README.md", "latency.md"):
        for factor in ("supernodal", "simplicial", "cholmod"):
            assert "\n## posegraph, %s\n" % factor in pages[name], (name, factor)
    assert "dashed: the 100 ms budget of a back end&#x27;s 10 Hz loop" in pages["latency.md"]


def test_the_overview_links_graphs_estimates_when_there_are_runs_graphs_estimates(tmp_path):
    # An ESKF result only: graphs estimates gemm, encoder and decoder runs, not ESKF's.
    _write(tmp_path / "r", "intel_core_i7_12700k", "s1", _stage("eskf", {"landmarks": 8}, 0.1, hw="intel_core_i7_12700k", units=12))
    assert "## Estimates" not in results_page.render_overview(results_page.load(str(tmp_path / "r")))
    _write(tmp_path / "r", "intel_core_i7_12700k", "s1", RESULT)          # a gemm
    overview = results_page.render_overview(results_page.load(str(tmp_path / "r")))
    assert "## Estimates" in overview
    assert "(%s)" % results_page.GRAPHS_REPORT in overview
    assert overview.index("## Estimates") < overview.index(results_page.MARKER)
