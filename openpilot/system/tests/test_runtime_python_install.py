import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from openpilot.common.basedir import BASEDIR


def _bash() -> str:
  # Windows' bash.exe alias may launch WSL instead of a usable local shell.
  git_bash = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
  executable = str(git_bash) if os.name == "nt" and git_bash.is_file() else shutil.which("bash")
  if executable is None:
    pytest.skip("bash is required for launcher integration tests")
  return executable


def _install(tmp_path: Path, *, installer="pip", offline_fail=False, online_fail=False,
             installed=False, broken_import=False, required=True, device=False, dependencies=False):
  source = (Path(BASEDIR) / "launch_chffrplus.sh").read_text(encoding="utf-8")
  functions = source[source.index("function install_runtime_python_package {"):source.index("function bootstrap_runtime_dependencies {")]
  # Simulate device markers without touching the host filesystem.
  functions = functions.replace("/TICI", "./mock_tici").replace("/AGNOS", "./mock_agnos")
  if device:
    (tmp_path / "mock_agnos").touch()
  mocks = r'''
DIR="$PWD/project with spaces"
PYDEPS="$DIR/pydeps"
installed="$MOCK_INSTALLED"
pip_ready=0
function command {
  if [[ "$*" == "-v uv" && "$MOCK_INSTALLER" != uv ]]; then return 1; fi
  builtin command "$@"
}
function fake_install {
  printf 'INSTALL:'
  printf ' <%s>' "$@"
  printf '\n'
  if [[ " $* " == *" --no-index "* ]]; then
    [[ "$MOCK_OFFLINE_FAIL" == 1 ]] && return 1
  else
    [[ "$MOCK_ONLINE_FAIL" == 1 ]] && return 1
  fi
  installed=1
  return 0
}
function python3 {
  if [[ "$1" == -c ]]; then
    [[ "$installed" == 1 && "$MOCK_BROKEN_IMPORT" != 1 ]]
  elif [[ "$*" == '-m pip --version' ]]; then
    [[ "$MOCK_INSTALLER" == pip || "$pip_ready" == 1 ]]
  elif [[ "$1 $2" == '-m ensurepip' ]]; then
    echo ENSUREPIP
    [[ "$MOCK_INSTALLER" == ensurepip ]] || return 1
    pip_ready=1
  elif [[ "$1 $2 $3" == '-m pip install' ]]; then
    fake_install pip "$@"
  else
    echo "Unexpected Python invocation: $*" >&2
    return 99
  fi
}
function uv { fake_install uv "$@"; }
'''
  script = tmp_path / "test_install.sh"
  script.write_text(mocks + functions + '\nensure_python_package serial pyserial "$MOCK_REQUIRED" "$MOCK_DEPENDENCIES"\n', encoding="utf-8")
  env = dict(os.environ, MOCK_INSTALLER=installer, MOCK_OFFLINE_FAIL=str(int(offline_fail)), MOCK_ONLINE_FAIL=str(int(online_fail)),
             MOCK_INSTALLED=str(int(installed)), MOCK_BROKEN_IMPORT=str(int(broken_import)), MOCK_REQUIRED=str(int(required)),
             MOCK_DEPENDENCIES=str(int(dependencies)))
  return subprocess.run([_bash(), script.name], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=30)


def test_existing_package_needs_no_installer(tmp_path):
  result = _install(tmp_path, installed=True, installer="none")
  assert result.returncode == 0, result.stderr
  assert "INSTALL:" not in result.stdout
  assert "ENSUREPIP" not in result.stdout


@pytest.mark.parametrize("installer", ["pip", "uv", "ensurepip"])
def test_missing_package_installs_from_wheel(tmp_path, installer):
  result = _install(tmp_path, installer=installer)
  assert result.returncode == 0, result.stderr
  assert result.stdout.count("INSTALL:") == 1
  assert "<--no-index>" in result.stdout
  assert "<--no-deps>" in result.stdout
  assert "project with spaces/pydeps>" in result.stdout
  assert "pyserial installed." in result.stdout
  if installer == "uv":
    assert "<--python> <python3> <--no-python-downloads>" in result.stdout
  if installer == "ensurepip":
    assert "ENSUREPIP" in result.stdout


@pytest.mark.parametrize("installer", ["pip", "uv"])
def test_ubuntu_retries_incompatible_wheel_online(tmp_path, installer):
  result = _install(tmp_path, installer=installer, offline_fail=True)
  assert result.returncode == 0, result.stderr
  installs = [line for line in result.stdout.splitlines() if line.startswith("INSTALL:")]
  assert len(installs) == 2
  assert "<--no-index>" in installs[0]
  assert "<--no-index>" not in installs[1]
  assert "<--no-deps>" not in installs[1]
  assert "pyserial installed." in result.stdout


def test_local_install_can_resolve_dependencies(tmp_path):
  result = _install(tmp_path, dependencies=True)
  assert result.returncode == 0, result.stderr
  assert "<--no-deps>" not in result.stdout


def test_device_never_retries_online(tmp_path):
  result = _install(tmp_path, offline_fail=True, device=True)
  assert result.returncode == 1
  assert result.stdout.count("INSTALL:") == 1
  assert "online package index" not in result.stdout


@pytest.mark.parametrize("required", [True, False])
@pytest.mark.parametrize("failure", ["install", "import", "installer"])
def test_failed_repair_blocks_only_required_packages(tmp_path, required, failure):
  result = _install(tmp_path, required=required, offline_fail=failure == "install", online_fail=failure == "install",
                    broken_import=failure == "import", installer="none" if failure == "installer" else "pip")
  assert result.returncode == int(required), result.stderr
  assert "pyserial installed." not in result.stdout
  assert ("not starting openpilot" if required else "continuing without it") in result.stdout


@pytest.mark.parametrize("package_state", ["missing", "installed", "unavailable"])
def test_agnos_startup_repairs_serial_before_updater_import(tmp_path, package_state):
  source = (Path(BASEDIR) / "launch_chffrplus.sh").read_text(encoding="utf-8")
  functions = source[source.index("function install_runtime_python_package {"):source.index("function bootstrap_runtime_dependencies {")]
  launch = source[source.index("function launch {"):]
  startup = launch[launch.index("  # hardware specific init"):launch.index("  # AGNOS must be current")]
  functions = functions.replace("/TICI", "./mock_tici").replace("/AGNOS", "./mock_agnos")
  startup = startup.replace("/AGNOS", "./mock_agnos")
  (tmp_path / "mock_agnos").touch()
  project = tmp_path / "project with spaces"
  wheels = project / "third_party/wheels"
  wheels.mkdir(parents=True)
  pydeps = project / "pydeps"
  pydeps.mkdir()
  wheel = Path(BASEDIR) / "third_party/wheels/pyserial-3.5-py2.py3-none-any.whl"
  if package_state != "unavailable":
    shutil.copy2(wheel, wheels / wheel.name)
  venv = tmp_path / "venv"
  subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, capture_output=True, timeout=60)
  python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
  env = {**os.environ, "BOOTSTRAP_PYTHON": python.as_posix(), "BOOTSTRAP_ROOT": project.as_posix(),
         "PYTHONPATH": str(pydeps), "PYTHONNOUSERSITE": "1", "PIP_CONFIG_FILE": os.devnull}
  assert subprocess.run([str(python), "-c", "import serial"], env=env, capture_output=True).returncode != 0
  if package_state == "installed":
    subprocess.run([str(python), "-m", "pip", "install", "--no-index", "--no-deps", "--target", str(pydeps), str(wheel)],
                   env=env, check=True, capture_output=True, timeout=30)
  script = tmp_path / "startup.sh"
  script.write_text(r'''
DIR="$BOOTSTRAP_ROOT"
PYDEPS="$DIR/pydeps"
python3() { "$BOOTSTRAP_PYTHON" "$@"; }
run_startup_command() { "$@"; }
agnos_init() { python3 -c 'import serial; assert serial.VERSION == "3.5"; print("UPDATER_IMPORT_OK")'; }
show_startup_failure() { echo "RECOVERY: $*"; exit 72; }
flock() { exit 73; }
''' + functions + startup.replace('python3 "$DIR/openpilot/common/build_time.py"', 'true'), encoding="utf-8")
  result = subprocess.run([_bash(), script.name], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=60)
  if package_state == "unavailable":
    assert result.returncode == 72, result.stdout + result.stderr
    assert "UPDATER_IMPORT_OK" not in result.stdout
    assert "RECOVERY: AGNOS startup dependency pyserial is unavailable" in result.stdout
    assert "online package index" not in result.stdout
  else:
    assert result.returncode == 0, result.stdout + result.stderr
    assert "UPDATER_IMPORT_OK" in result.stdout
    if package_state == "installed":
      assert "installing from local wheel" not in result.stdout
    else:
      assert result.stdout.index("pyserial installed.") < result.stdout.index("UPDATER_IMPORT_OK")


def test_bootstrap_runtime_dependencies_single_python_and_cache(tmp_path):
  source = (Path(BASEDIR) / "launch_chffrplus.sh").read_text(encoding="utf-8")
  bootstrap = source[source.index("function bootstrap_runtime_dependencies {"):source.index("function show_agnos_update_failure {")]
  bootstrap = bootstrap.replace("/AGNOS", "./mock_agnos").replace("/TICI", "./mock_tici").replace("/VERSION", "./mock_version")

  (tmp_path / "mock_agnos").touch()
  (tmp_path / "mock_tici").touch()
  version_file = tmp_path / "mock_version"
  version_file.write_text("20.8-carrot-bt1\n", encoding="utf-8")

  project = tmp_path / "project"
  pydeps = project / "pydeps"
  pydeps.mkdir(parents=True)
  (project / ".gitattributes").touch()

  for mod in (
    "serial", "msgpack", "aiohttp", "aiortc", "av", "pylibsrtp", "psutil",
    "crcmod", "jsonrpc", "qrcode", "raylib", "brotli", "usb", "eigen",
    "libjpeg", "json11", "catch2", "shapely",
  ):
    (pydeps / f"{mod}.py").write_text("", encoding="utf-8")

  cv2_path = pydeps / "cv2.py"
  cv2_path.write_text(
    "import types\n__version__ = '4.13.0'\ndnn = types.SimpleNamespace(readNetFromONNX=lambda *a: None)\n",
    encoding="utf-8",
  )

  acados_dir = pydeps / "acados"
  acados_dir.mkdir()
  (acados_dir / "__init__.py").write_text("", encoding="utf-8")
  (acados_dir / "acados_template.py").write_text("class AcadosOcpSolver: pass\n", encoding="utf-8")
  (pydeps / "casadi.py").write_text("class SX: pass\n", encoding="utf-8")

  dist_info = pydeps / "comma_deps_raylib-6.0.0.1.post103.dist-info"
  dist_info.mkdir()
  (dist_info / "METADATA").write_text(
    "Metadata-Version: 2.1\nName: comma-deps-raylib\nVersion: 6.0.0.1.post103\n",
    encoding="utf-8",
  )

  script = tmp_path / "run_bootstrap.sh"
  script.write_text(
    'DIR="$BOOTSTRAP_ROOT"\n'
    'PYDEPS="$DIR/pydeps"\n'
    'python3() { "$BOOTSTRAP_PYTHON" "$@"; }\n'
    'ensure_python_package() { echo "FALLBACK_CALLED:$*"; return 91; }\n'
    + bootstrap
    + "\nbootstrap_runtime_dependencies\n",
    encoding="utf-8",
  )

  venv = tmp_path / "venv"
  subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, capture_output=True, timeout=60)
  python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

  base_env = {
    **os.environ,
    "BOOTSTRAP_PYTHON": python.as_posix(),
    "BOOTSTRAP_ROOT": project.as_posix(),
    "PYTHONPATH": str(pydeps),
    "PYTHONNOUSERSITE": "1",
  }
  base_env.pop("CARROT_SKIP_DEP_CACHE", None)

  stamp_file = pydeps / ".bootstrap_ok"

  def run(extra_env=None):
    env = {**base_env, **(extra_env or {})}
    return subprocess.run([_bash(), script.name], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=30)

  # Run 1 (cold): executes single-Python check and writes .bootstrap_ok
  r1 = run()
  assert r1.returncode == 0, r1.stdout + r1.stderr
  assert "Runtime Python dependencies already installed." in r1.stdout
  assert "FALLBACK_CALLED" not in r1.stdout
  assert stamp_file.is_file()

  # Run 2 (warm cache hit)
  r2 = run()
  assert r2.returncode == 0, r2.stdout + r2.stderr
  assert "Runtime Python dependencies already verified (cached)." in r2.stdout
  assert "FALLBACK_CALLED" not in r2.stdout

  # Run 3 (CARROT_SKIP_DEP_CACHE=1): bypasses cache and re-runs single-Python check
  r3 = run({"CARROT_SKIP_DEP_CACHE": "1"})
  assert r3.returncode == 0, r3.stdout + r3.stderr
  assert "Runtime Python dependencies already installed." in r3.stdout
  assert "verified (cached)" not in r3.stdout

  # Run 4 (AGNOS /VERSION changed): invalidates cache and re-verifies
  version_file.write_text("21.0\n", encoding="utf-8")
  r4 = run()
  assert r4.returncode == 0, r4.stdout + r4.stderr
  assert "Runtime Python dependencies already installed." in r4.stdout
  assert "verified (cached)" not in r4.stdout
  assert stamp_file.is_file()

  # Run 5 (missing module): invalidates cache, removes .bootstrap_ok, falls back to ensure_python_package
  version_file.write_text("20.8-carrot-bt1\n", encoding="utf-8")
  shapely_path = pydeps / "shapely.py"
  shapely_path.unlink()
  r5 = run()
  assert r5.returncode == 1, r5.stdout + r5.stderr
  assert "FALLBACK_CALLED" in r5.stdout
  assert not stamp_file.exists()

  # Run 6 (broken version): restores shapely, breaks cv2.__version__, falls back cleanly
  shapely_path.write_text("", encoding="utf-8")
  r_warm = run()
  assert r_warm.returncode == 0, r_warm.stdout + r_warm.stderr
  assert stamp_file.is_file()

  cv2_path.write_text(
    "import types\n__version__ = '4.12.0-invalid'\ndnn = types.SimpleNamespace(readNetFromONNX=lambda *a: None)\n",
    encoding="utf-8",
  )
  r6 = run()
  assert r6.returncode == 1, r6.stdout + r6.stderr
  assert "FALLBACK_CALLED" in r6.stdout
  assert not stamp_file.exists()
