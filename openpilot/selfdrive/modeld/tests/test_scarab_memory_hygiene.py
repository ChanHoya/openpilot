import subprocess
import sys
from types import SimpleNamespace


def test_importing_modeld_does_not_eagerly_import_tinygrad():
  code = (
    "import sys; "
    "import openpilot.selfdrive.modeld.modeld; "
    "assert not any(m == 'tinygrad' or m.startswith('tinygrad.') for m in sys.modules), "
    "[m for m in sys.modules if 'tinygrad' in m]"
  )
  result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert result.returncode == 0, result.stdout + result.stderr


def test_signal_color_observer_skips_missing_artifact_and_scarab(tmp_path, monkeypatch):
  from openpilot.common import big_model_catalog as catalog
  from openpilot.selfdrive.modeld import signal_color_shadow
  from openpilot.system.manager import process_config

  shadow_dir = tmp_path / "signal-color-shadow"
  shadow_dir.mkdir()
  monkeypatch.setattr(signal_color_shadow, "DIRECTORY", shadow_dir)
  monkeypatch.setattr(signal_color_shadow, "requested", lambda *args, **kwargs: True)

  cp = SimpleNamespace(notCar=False)
  assert process_config.signal_color_observer(True, None, cp) is False

  (shadow_dir / "installed.json").write_text("{}", encoding="utf-8")

  monkeypatch.setattr(catalog, "internal_id", lambda *args, **kwargs: "scarab")
  assert process_config.signal_color_observer(True, None, cp) is False

  monkeypatch.setattr(catalog, "internal_id", lambda *args, **kwargs: "cd210")
  assert process_config.signal_color_observer(True, None, cp) is True
  assert process_config.signal_color_observer(False, None, cp) is False
