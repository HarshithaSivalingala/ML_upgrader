import functools
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Optional
from urllib import error as url_error, request as url_request

import streamlit as st
from dotenv import load_dotenv
from packaging import version as packaging_version
from packaging.requirements import InvalidRequirement, Requirement

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import repo_upgrader

load_dotenv()

SELECT_LIBRARY_PLACEHOLDER = "-- Select a library --"
SELECT_VERSION_PLACEHOLDER = "-- Select a version --"
SPEC_PREFIXES = (">", "<", "=", "!", "~")


def _normalize_version_specifier(raw: str) -> str:
    value = (raw or "").strip()
    if not value:
        return ""
    if value[0] not in SPEC_PREFIXES:
        return f"=={value}"
    return value


def _parse_requirements_file(path: str):
    packages = []
    seen = set()
    try:
        with open(path, "r") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith(("-r", "--", "-c")):
                    continue
                try:
                    requirement = Requirement(stripped)
                except InvalidRequirement:
                    continue
                name = requirement.name
                if name and name.lower() not in seen:
                    seen.add(name.lower())
                    packages.append(name)
    except OSError:
        return []
    return packages


def _discover_requirements_packages(repo_root: str):
    packages = []
    seen = set()
    for root, _, files in os.walk(repo_root):
        if "requirements.txt" in files:
            file_path = os.path.join(root, "requirements.txt")
            for name in _parse_requirements_file(file_path):
                lowered = name.lower()
                if lowered not in seen:
                    seen.add(lowered)
                    packages.append(name)
    return sorted(packages, key=lambda item: item.lower())


@functools.lru_cache(maxsize=64)
def _fetch_available_versions(package: str):
    package = (package or "").strip()
    if not package:
        return []

    url = f"https://pypi.org/pypi/{package}/json"
    try:
        with url_request.urlopen(url, timeout=5) as response:
            if response.status != 200:
                return []
            data = json.loads(response.read().decode("utf-8"))
    except (url_error.URLError, url_error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError):
        return []

    releases = data.get("releases") or {}
    pairs = []
    for ver, files in releases.items():
        if not files:
            continue
        try:
            parsed = packaging_version.parse(ver)
        except Exception:
            continue
        pairs.append((parsed, ver))

    pairs.sort(key=lambda item: item[0], reverse=True)
    return [ver for _, ver in pairs[:50]]


def _write_filtered_zip(source_dir: str, destination_zip: str, excluded_dirs=None):
    excluded = set(excluded_dirs or [])
    with zipfile.ZipFile(destination_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for root, dirs, files in os.walk(source_dir):
            dirs[:] = [d for d in dirs if d not in excluded]
            for filename in files:
                file_path = os.path.join(root, filename)
                rel_path = os.path.relpath(file_path, source_dir)
                archive.write(file_path, rel_path)


def _parse_runtime_command(raw: str):
    raw = (raw or "").strip()
    if not raw:
        return None

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return raw

    if isinstance(parsed, str):
        parsed = parsed.strip()
        if not parsed:
            raise ValueError("Runtime command string cannot be empty.")
        return parsed

    if isinstance(parsed, list):
        command_parts = []
        for item in parsed:
            if isinstance(item, (str, int, float)):
                command_parts.append(str(item))
            else:
                raise ValueError("Runtime command list items must be strings or numbers.")
        if not command_parts:
            raise ValueError("Runtime command list cannot be empty.")
        return command_parts

    raise ValueError("Runtime command must be a JSON string or list of strings.")


def _parse_runtime_env(raw: str):
    raw = (raw or "").strip()
    if not raw:
        return {}

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Runtime environment must be valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError('Runtime environment must be a JSON object, e.g. {"PYTHONPATH": "src"}.')

    normalized = {}
    for key, value in parsed.items():
        if not isinstance(key, str):
            raise ValueError("Runtime environment keys must be strings.")
        normalized[key] = "" if value is None else str(value)
    return normalized


def _parse_setup_commands(raw: str):
    raw = (raw or "").strip()
    if not raw:
        return []

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return [line.strip() for line in raw.splitlines() if line.strip()]

    if not isinstance(parsed, list):
        raise ValueError("Setup commands must be a JSON array.")

    normalized = []
    for idx, entry in enumerate(parsed):
        label = f"Setup command #{idx + 1}"
        if isinstance(entry, str):
            stripped = entry.strip()
            if not stripped:
                raise ValueError(f"{label} cannot be empty.")
            normalized.append(stripped)
        elif isinstance(entry, (list, tuple)):
            command_parts = []
            for part in entry:
                if isinstance(part, (str, int, float)):
                    command_parts.append(str(part))
                else:
                    raise ValueError(f"{label} list items must be strings or numbers.")
            if not command_parts:
                raise ValueError(f"{label} list cannot be empty.")
            normalized.append(command_parts)
        elif isinstance(entry, (int, float)):
            normalized.append(str(entry))
        else:
            raise ValueError(f"{label} must be a string or list of strings.")
    return normalized


def _render_ui_skin():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
        html, body, [class*="css"] { font-family: "Space Grotesk", sans-serif; }
        .hero-card {
            padding: 1rem 1.2rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #f6f8fc 0%, #edf5ff 100%);
            border: 1px solid #d9e5f5;
            margin-bottom: 0.8rem;
        }
        .step-title { font-size: 1.05rem; font-weight: 700; margin-top: 0.45rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="ML Repo Upgrader", page_icon="🔄", layout="wide")
    _render_ui_skin()

    st.markdown(
        """
        <div class="hero-card">
            <h2 style="margin:0;">🔄 ML Repository Upgrader</h2>
            <p style="margin:0.35rem 0 0 0;">
                Upgrade legacy ML repositories with framework-aware migration and optional dependency pinning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    runtime_ui_state = {
        "enabled": False,
        "command": '["python", "main.py"]',
        "timeout": 180,
        "skip_install": False,
        "force_reinstall": False,
        "shell": False,
        "cwd": "",
        "env": '{"PYTHONPATH": "src"}',
        "max_log_chars": 6000,
        "setup_commands": "",
        "compare_outputs": True,
    }

    with st.sidebar:
        st.header("⚙️ Run Settings")

        existing_api_key = os.getenv("OPENROUTER_API_KEY", "")
        api_key_input = st.text_input(
            "OpenRouter API Key",
            type="password",
            help="Leave empty to use OPENROUTER_API_KEY from your environment.",
        )
        if api_key_input:
            os.environ["OPENROUTER_API_KEY"] = api_key_input
            st.success("✅ API key set for this session")
        elif existing_api_key:
            st.info("Using OPENROUTER_API_KEY from environment.")
        else:
            st.warning("⚠️ Add an OpenRouter key to run upgrades.")

        model = st.selectbox(
            "Model",
            ["openai/gpt-4o-mini", "openai/gpt-4o", "openai/gpt-4", "anthropic/claude-3.5-sonnet"],
            index=0,
            help="Choose the OpenRouter model.",
        )

        with st.expander("Advanced Processing", expanded=False):
            max_retries = st.slider("Max retries per file", 1, 10, 5)
            os.environ["ML_UPGRADER_MAX_RETRIES"] = str(max_retries)

            upgrade_mode = st.radio(
                "Processing mode",
                options=["🎯 Smart (Dependency-Aware)", "⚡ Fast (Parallel)"],
                index=0,
                help=(
                    "Smart mode is safer for inter-file compatibility. "
                    "Fast mode is quicker but may break cross-file assumptions."
                ),
            )
            use_dependency_order = upgrade_mode.startswith("🎯")
            if use_dependency_order:
                st.info("Smart mode selected: dependency-ordered upgrade.")
            else:
                st.warning("Fast mode selected: less safe for tightly-coupled repos.")

            runtime_ui_state["enabled"] = st.checkbox(
                "Enable runtime validation",
                value=runtime_ui_state["enabled"],
                help="Run a smoke command after upgrades.",
            )
            if runtime_ui_state["enabled"]:
                runtime_ui_state["command"] = st.text_area(
                    "Runtime command (string or JSON list)",
                    value=runtime_ui_state["command"],
                    help='Examples: "python main.py" or ["python", "main.py"]',
                )
                runtime_ui_state["timeout"] = st.number_input(
                    "Runtime timeout (seconds)",
                    min_value=1,
                    max_value=3600,
                    value=int(runtime_ui_state["timeout"]),
                    step=10,
                )
                runtime_ui_state["skip_install"] = st.checkbox("Skip dependency installation", value=False)
                runtime_ui_state["force_reinstall"] = st.checkbox("Force reinstall dependencies", value=False)
                runtime_ui_state["shell"] = st.checkbox("Use shell execution", value=False)
                runtime_ui_state["cwd"] = st.text_input(
                    "Working directory (optional)", value="", help="Relative path from repository root."
                )
                runtime_ui_state["env"] = st.text_area(
                    "Environment variables (JSON)",
                    value=runtime_ui_state["env"],
                    help='Example: {"PYTHONPATH": "src"}',
                )
                runtime_ui_state["setup_commands"] = st.text_area(
                    "Setup commands (optional)",
                    value="",
                    help="Newline commands or JSON array.",
                )
                runtime_ui_state["max_log_chars"] = st.number_input(
                    "Max runtime log characters",
                    min_value=0,
                    max_value=20000,
                    value=int(runtime_ui_state["max_log_chars"]),
                    step=500,
                )
                runtime_ui_state["compare_outputs"] = st.checkbox(
                    "Compare runtime outputs against baseline",
                    value=True,
                )
            else:
                runtime_ui_state["compare_outputs"] = False

    st.markdown('<div class="step-title">Step 1. Upload Repository</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload repository (.zip)", type=["zip"])
    if not uploaded_file:
        st.caption("Upload a repository zip to continue.")
        return
    if not os.getenv("OPENROUTER_API_KEY"):
        st.error("❌ Please set an OpenRouter API key in the sidebar or .env before running an upgrade.")
        return

    temp_dir = tempfile.mkdtemp()
    old_repo_path = os.path.join(temp_dir, "old_repo")
    new_repo_path = os.path.join(temp_dir, "new_repo")

    try:
        zip_path = os.path.join(temp_dir, "uploaded.zip")
        with open(zip_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(old_repo_path)

        python_files = []
        for root, _, files in os.walk(old_repo_path):
            for file in files:
                if file.endswith(".py"):
                    python_files.append(os.path.relpath(os.path.join(root, file), old_repo_path))

        req_packages = _discover_requirements_packages(old_repo_path)
        c1, c2, c3 = st.columns(3)
        c1.metric("Python Files", len(python_files))
        c2.metric("Detected Packages", len(req_packages))
        c3.metric("Repo Ready", "Yes")

        with st.expander("Preview repository files", expanded=False):
            for path in python_files[:20]:
                st.text(f"📄 {path}")
            if len(python_files) > 20:
                st.caption(f"... and {len(python_files) - 20} more files")

        st.markdown('<div class="step-title">Step 2. Migration Focus</div>', unsafe_allow_html=True)
        framework_focus = st.selectbox(
            "Primary migration framework",
            options=["Auto-detect from code", "TensorFlow", "PyTorch", "OpenCV"],
            index=0,
        )
        framework_focus_env = {
            "Auto-detect from code": "",
            "TensorFlow": "tensorflow",
            "PyTorch": "pytorch",
            "OpenCV": "opencv",
        }[framework_focus]

        st.markdown('<div class="step-title">Step 3. Dependency Version Target (Optional)</div>', unsafe_allow_html=True)
        enable_dependency_override = st.checkbox(
            "Pin one dependency version during upgrade",
            value=True,
            help="Turn off to run code migration only.",
        )
        library_choice = None
        version_choice = None

        if enable_dependency_override:
            if req_packages:
                library_selection = st.selectbox(
                    "Library name",
                    options=[SELECT_LIBRARY_PLACEHOLDER] + req_packages,
                    index=0,
                    key="dep_library",
                )
                if library_selection != SELECT_LIBRARY_PLACEHOLDER:
                    library_choice = library_selection
                    versions_list = _fetch_available_versions(library_choice)
                    if versions_list:
                        version_selection = st.selectbox(
                            "Target version",
                            options=[SELECT_VERSION_PLACEHOLDER] + versions_list,
                            index=0,
                            key="dep_version",
                        )
                        if version_selection != SELECT_VERSION_PLACEHOLDER:
                            version_choice = version_selection
                    else:
                        manual_version = st.text_input(
                            "Target version/specifier",
                            placeholder="e.g. 2.2.2 or >=2.1",
                            key="dep_manual_version",
                        )
                        if manual_version.strip():
                            version_choice = manual_version.strip()
            else:
                manual_library = st.text_input("Library name", placeholder="e.g. torch", key="dep_manual_library")
                manual_version = st.text_input(
                    "Target version/specifier",
                    placeholder="e.g. 2.2.2 or >=2.1",
                    key="dep_manual_version",
                )
                if manual_library.strip():
                    library_choice = manual_library.strip()
                if manual_version.strip():
                    version_choice = manual_version.strip()

        st.info(
            "Migration focus controls framework conversion behavior. "
            "Dependency target updates requirements/setup package versions."
        )

        st.markdown('<div class="step-title">Step 4. Start Upgrade</div>', unsafe_allow_html=True)
        if not st.button("🚀 Start Upgrade", type="primary", use_container_width=True):
            return

        if enable_dependency_override and (not library_choice or not version_choice):
            st.error("Select both library and target version (or disable dependency override).")
            return

        dependency_overrides = None
        if enable_dependency_override:
            dependency_overrides = {library_choice: _normalize_version_specifier(version_choice)}

        runtime_config_payload = None
        if runtime_ui_state["enabled"]:
            try:
                runtime_command = _parse_runtime_command(runtime_ui_state["command"])
                if runtime_command is None:
                    st.error("Runtime command is required when runtime validation is enabled.")
                    return
                runtime_env = _parse_runtime_env(runtime_ui_state["env"])
                setup_commands = _parse_setup_commands(runtime_ui_state["setup_commands"])
            except ValueError as exc:
                st.error(f"Runtime config error: {exc}")
                return

            runtime_config_payload = {
                "command": runtime_command,
                "timeout": int(runtime_ui_state["timeout"]),
                "skip_install": bool(runtime_ui_state["skip_install"]),
                "force_reinstall": bool(runtime_ui_state["force_reinstall"]),
                "shell": bool(runtime_ui_state["shell"]),
                "max_log_chars": int(runtime_ui_state["max_log_chars"]),
                "env": runtime_env,
            }
            runtime_cwd = (runtime_ui_state["cwd"] or "").strip()
            if runtime_cwd:
                runtime_config_payload["cwd"] = runtime_cwd
            if setup_commands:
                runtime_config_payload["setup_commands"] = setup_commands

        with st.spinner("🔄 Upgrading repository..."):
            st.subheader("🔍 Upgrade Progress")
            progress_bar = st.progress(0)
            status_text = st.empty()
            log_placeholder = st.empty()
            log_messages = []

            def handle_progress(message: str, progress: Optional[float]) -> None:
                clean_message = (message or "").strip()
                if progress is not None:
                    try:
                        numeric_progress = int(round(float(progress)))
                    except (TypeError, ValueError):
                        numeric_progress = None
                    if numeric_progress is not None:
                        progress_bar.progress(max(0, min(100, numeric_progress)))
                if clean_message:
                    status_text.text(clean_message)
                    log_messages.append(clean_message)
                    log_placeholder.text("\n".join(log_messages[-50:]))

            os.environ["OPENROUTER_MODEL"] = model
            prev_focus = os.getenv("ML_UPGRADER_FRAMEWORK_FOCUS")
            if framework_focus_env:
                os.environ["ML_UPGRADER_FRAMEWORK_FOCUS"] = framework_focus_env
            else:
                os.environ.pop("ML_UPGRADER_FRAMEWORK_FOCUS", None)

            runtime_config_path = None
            prev_runtime_cfg = os.getenv("ML_UPGRADER_RUNTIME_CONFIG")
            try:
                if runtime_config_payload is not None:
                    runtime_temp = tempfile.NamedTemporaryFile("w", delete=False, suffix=".json")
                    json.dump(runtime_config_payload, runtime_temp, indent=2)
                    runtime_temp.flush()
                    runtime_temp.close()
                    runtime_config_path = runtime_temp.name
                    os.environ["ML_UPGRADER_RUNTIME_CONFIG"] = runtime_config_path

                report_path = repo_upgrader.upgrade_repo(
                    old_repo_path,
                    new_repo_path,
                    dependency_overrides=dependency_overrides,
                    verify_runtime_outputs=runtime_ui_state["enabled"] and runtime_ui_state["compare_outputs"],
                    progress_callback=handle_progress,
                    use_dependency_order=use_dependency_order,
                )
            finally:
                if runtime_config_path and os.path.exists(runtime_config_path):
                    os.unlink(runtime_config_path)
                if prev_runtime_cfg is not None:
                    os.environ["ML_UPGRADER_RUNTIME_CONFIG"] = prev_runtime_cfg
                else:
                    os.environ.pop("ML_UPGRADER_RUNTIME_CONFIG", None)
                if prev_focus is not None:
                    os.environ["ML_UPGRADER_FRAMEWORK_FOCUS"] = prev_focus
                else:
                    os.environ.pop("ML_UPGRADER_FRAMEWORK_FOCUS", None)

            output_zip = os.path.join(temp_dir, "upgraded_repo.zip")
            _write_filtered_zip(new_repo_path, output_zip, excluded_dirs={".venv", ".ml_upgrader_venv", "__pycache__"})
            progress_bar.progress(100)
            status_text.text("✅ Upgrade complete")

        st.success("🎉 Repository upgraded successfully")
        summary_tab, report_tab, download_tab = st.tabs(["Summary", "Report", "Downloads"])

        with summary_tab:
            if os.path.exists(report_path):
                report_content = Path(report_path).read_text(encoding="utf-8")
                success_count = "0"
                failed_count = "0"
                if "**Successful:**" in report_content:
                    for line in report_content.split("\n"):
                        if "**Successful:**" in line:
                            success_count = line.split("**Successful:** ")[1].strip()
                        if "**Failed:**" in line:
                            failed_count = line.split("**Failed:** ")[1].strip()
                c_ok, c_fail = st.columns(2)
                c_ok.metric("✅ Successfully Upgraded", success_count)
                c_fail.metric("❌ Failed", failed_count)

        with report_tab:
            if os.path.exists(report_path):
                st.markdown(Path(report_path).read_text(encoding="utf-8"))

        with download_tab:
            if os.path.exists(output_zip):
                with open(output_zip, "rb") as f:
                    st.download_button(
                        "📦 Download Upgraded Repository",
                        f.read(),
                        file_name="upgraded_repo.zip",
                        mime="application/zip",
                        use_container_width=True,
                    )
            if os.path.exists(report_path):
                st.download_button(
                    "📄 Download Upgrade Report",
                    Path(report_path).read_text(encoding="utf-8"),
                    file_name="UPGRADE_REPORT.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

    except Exception as e:
        st.error(f"Error processing upload: {str(e)}")
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    main()
