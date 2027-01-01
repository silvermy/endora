"""
tests/test_no_dead_settings.py

Every setting must be read by something.

By 2026-12 the registry held 29 settings no code read: thresholds from the
wave, fist and palm gestures, and the ones the v1.9.121 geometry rewrite
replaced. Some stayed in the tuning docs, which told people with missed raises
to lower a number that did nothing.
"""
import io
import re
import tokenize
from pathlib import Path

from config import settings as settings_mod
from config.registry import REGISTRY
from config.settings import Settings

ROOT = Path(__file__).parent.parent


def _code_words() -> set:
    """Every identifier and string word outside config/, comments excluded."""
    words = set()
    for d in ("cameras", "core", "output", "."):
        for p in (ROOT / d).glob("*.py" if d == "." else "**/*.py"):
            for tok in tokenize.generate_tokens(io.StringIO(p.read_text()).readline):
                if tok.type != tokenize.COMMENT:
                    words.update(re.findall(r"\w+", tok.string))
    return words


def test_every_setting_is_read_somewhere():
    words = _code_words()
    assert [f.key for f in REGISTRY if f.key not in words] == []


def test_a_file_naming_removed_settings_still_loads(tmp_path, monkeypatch):
    """The Jetson's settings.yaml still carries several of them."""
    old = tmp_path / "settings.yaml"
    old.write_text("arm_above_head_tolerance: 0.05\nfist_curl_threshold: 0.75\n"
                   "wave_velocity_threshold_px: 10\nraise_elevation_min: 0.77\n")
    monkeypatch.setattr(settings_mod, "Path",
                        lambda p: old if str(p) == "/data/settings.yaml" else tmp_path / "none")
    monkeypatch.setattr(settings_mod, "HA_OPTIONS_PATH", tmp_path / "none")
    s = Settings.load()
    assert s._ignored == ["arm_above_head_tolerance", "fist_curl_threshold",
                          "wave_velocity_threshold_px"]
    assert s.raise_elevation_min == 0.77
    assert not hasattr(s, "arm_above_head_tolerance")
    assert s.source_of("fist_curl_threshold") == "default"


def test_startup_reports_the_ignored_names():
    """From main, once logging works: 1.9.225 logged it inside load(), which
    runs first, and the line never appeared on the Jetson."""
    import ast
    tree = ast.parse((ROOT / "main.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "_log_effective_gesture_settings")
    lines = []

    class Log:
        def info(self, msg, *args):
            lines.append(msg % args if args else msg)

    ns = {"GESTURE_CRITICAL": ["raise_elevation_min"]}
    exec(compile(ast.Module([fn], []), "main.py", "exec"), ns)
    s = Settings()
    s._ignored = ["fist_curl_threshold"]
    ns[fn.name](Log(), s)
    assert any("Ignoring 1 names" in l and "fist_curl_threshold" in l for l in lines)
