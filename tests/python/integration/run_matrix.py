"""Run the integration scenarios with each requested DSS Python interpreter."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime
from urllib.parse import quote
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[3]
VERSIONS = ["3.{}".format(minor) for minor in range(6, 16)]


def deploy_plugin(client, plugin_id, archive_path, report_dir):
    installed = {plugin["id"] for plugin in client.list_plugins()}
    with archive_path.open("rb") as archive:
        if plugin_id in installed:
            future = client.get_plugin(plugin_id).start_update_from_zip(archive)
        else:
            future = client.start_install_plugin_from_archive(archive)
        result = future.wait_for_result()
    diagnostic = {key: result[key] for key in ("success", "errorMessage", "installationError", "messages")
                  if key in result}
    (report_dir / "plugin-installation.json").write_text(json.dumps(diagnostic, indent=2))
    if not result.get("success"):
        raise RuntimeError("Plugin deployment failed: {}".format(json.dumps(diagnostic)))


def prepare_environment(client, name, interpreter, descriptor, requirements):
    existing = {env["envName"] for env in client.list_code_envs()
                if env["envLang"].upper() == "PYTHON"}
    if name not in existing:
        # Install core and plugin packages together in update_packages below.
        client.create_code_env("PYTHON", name, "DESIGN_MANAGED", params={
            "pythonInterpreter": interpreter,
            "conda": descriptor.get("forceConda", False),
            "installCorePackages": False,
            "corePackagesSet": descriptor["corePackagesSet"],
            "installJupyterSupport": descriptor["installJupyterSupport"],
        })
    code_env = client.get_code_env("PYTHON", name)
    settings = code_env.get_settings()
    actual = settings.get_raw()["desc"]
    if actual["pythonInterpreter"] != interpreter or actual["deploymentMode"] != "DESIGN_MANAGED":
        raise ValueError("{} is not a matrix environment for {}".format(name, interpreter))
    for key in ("installCorePackages", "corePackagesSet", "installJupyterSupport"):
        actual[key] = descriptor[key]
    settings.set_required_packages(requirements)
    settings.save()
    code_env.update_packages()


def run_tests(config_path, report_dir):
    command = [sys.executable, "-m", "pytest", "tests/python/integration/test_scenario.py",
               "-v", "-o", "addopts=", "-o", "usefixtures=",
               "--alluredir=" + str(report_dir / "allure"),
               "--junitxml=" + str(report_dir / "junit.xml")]
    environment = os.environ.copy()
    environment["PLUGIN_INTEGRATION_TEST_INSTANCE"] = str(config_path)
    with (report_dir / "pytest.log").open("w") as log:
        status = subprocess.call(command, cwd=str(ROOT), env=environment,
                                 stdout=log, stderr=subprocess.STDOUT)
    if status:
        return {"status": "failed", "exit_code": status}
    suites = ET.parse(str(report_dir / "junit.xml")).getroot()
    cases = list(suites.iter("testcase"))
    skipped = sum(case.find("skipped") is not None for case in cases)
    if len(cases) != 5 or skipped:
        raise RuntimeError("Expected five executed scenarios; found {} cases, {} skipped".format(len(cases), skipped))
    return {"status": "passed", "scenarios": len(cases)}


def run_matrix(client, plugin, host_config, target, versions, report_dir, binary_only=False):
    descriptor = json.loads((ROOT / "code-env/python/desc.json").read_text())
    requirements = (ROOT / "code-env/python/spec/requirements.txt").read_text()
    if binary_only:
        requirements = "--only-binary=numpy,pandas,scipy,statsmodels\n" + requirements
    original = plugin.get_settings().get_raw().get("codeEnvName")
    results = {}
    with tempfile.TemporaryDirectory(prefix="timeseries-integration-") as temporary:
        config_path = Path(temporary) / "instance.json"
        try:
            for version in versions:
                interpreter = "PYTHON" + version.replace(".", "")
                config_path.write_text(json.dumps({target + "-" + interpreter: host_config}))
                name = "timeseries-integration-py" + version.replace(".", "")
                version_dir = report_dir / interpreter
                version_dir.mkdir()
                print("{}: preparing {}".format(version, name), flush=True)
                try:
                    prepare_environment(client, name, interpreter, descriptor, requirements)
                    settings = plugin.get_settings()
                    settings.set_code_env(name)
                    settings.save()
                    print("{}: running five scenarios; log: {}".format(version, version_dir / "pytest.log"), flush=True)
                    results[version] = run_tests(config_path, version_dir)
                except Exception as error:
                    # Preserve setup failures and continue testing independent interpreters.
                    (version_dir / "error.log").write_text(traceback.format_exc())
                    results[version] = {"status": "error", "error": str(error)}
                print("{}: {}".format(version, results[version]["status"]), flush=True)
                (report_dir / "summary.json").write_text(json.dumps(results, indent=2))
        finally:
            settings = plugin.get_settings()
            if original is None:
                settings.get_raw().pop("codeEnvName", None)
            else:
                settings.set_code_env(original)
            settings.save()
            print("Restored plugin code environment: {}".format(original), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=os.environ.get("PLUGIN_INTEGRATION_TEST_INSTANCE"),
                        help="Path to the integration framework's instance_config.json")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--target", help="Target in instance_config.json (required if it contains multiple targets)")
    targets.add_argument("--all-targets", action="store_true", help="Run all configured DSS targets sequentially")
    parser.add_argument("--versions", nargs="+", choices=VERSIONS,
                        help="DSS Python versions to exercise; defaults to each target's configured versions within 3.6-3.15")
    parser.add_argument("--plugin-archive", type=Path,
                        help="Install this plugin archive before testing; otherwise test the installed plugin")
    parser.add_argument("--report-dir", type=Path, help="New directory for logs, JUnit and Allure results")
    parser.add_argument("--binary-only", action="store_true",
                        help="Require compiled wheels for NumPy, pandas, SciPy and statsmodels")
    args = parser.parse_args()
    if not args.config:
        parser.error("Set --config or PLUGIN_INTEGRATION_TEST_INSTANCE")
    config = json.loads(Path(args.config).expanduser().read_text())
    if not config:
        parser.error("The instance configuration contains no targets")
    target = args.target
    if target is None and len(config) == 1:
        target = next(iter(config))
    if not args.all_targets and target not in config:
        parser.error("Select --target from {}, or use --all-targets".format(", ".join(config)))
    selected_targets = list(config) if args.all_targets else [target]
    report_dir = args.report_dir or ROOT / "tests/allure_report" / datetime.now().strftime("matrix-%Y%m%d-%H%M%S")
    report_dir = report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=False)

    import dataikuapi
    plugin_id = json.loads((ROOT / "plugin.json").read_text())["id"]
    print("Reports: {}".format(report_dir), flush=True)
    outcomes = {}
    for target in selected_targets:
        target_dir = report_dir / ("target-" + quote(target, safe="")) if args.all_targets else report_dir
        if args.all_targets:
            target_dir.mkdir()
        try:
            host = config[target]
            configured = host["python_interpreter"]
            versions = args.versions or [version for version in VERSIONS
                                        if "PYTHON" + version.replace(".", "") in configured]
            missing = [version for version in versions if "PYTHON" + version.replace(".", "") not in configured]
            if not versions or missing:
                raise ValueError("{}: no configured versions to test, or requested versions unavailable: {}".format(target, missing))
            users = host["users"]
            api_key = users["admin"] if "admin" in users else users[users["default"]]
            client = dataikuapi.DSSClient(host["url"].rstrip("/"), api_key)
            if args.plugin_archive:
                deploy_plugin(client, plugin_id, args.plugin_archive, target_dir)
            plugin = client.get_plugin(plugin_id)
            print("{}: testing Python {}".format(target, ", ".join(versions)), flush=True)
            results = run_matrix(client, plugin, host, target, versions, target_dir, args.binary_only)
            outcomes[target] = {"status": "passed" if all(result["status"] == "passed" for result in results.values()) else "failed",
                                "versions": results}
        except Exception as error:
            (target_dir / "error.log").write_text(traceback.format_exc())
            outcomes[target] = {"status": "error", "error": str(error)}
            print("{}: error: {}".format(target, error), flush=True)
        if args.all_targets:
            (report_dir / "summary.json").write_text(json.dumps(outcomes, indent=2))
    return 0 if all(result["status"] == "passed" for result in outcomes.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
