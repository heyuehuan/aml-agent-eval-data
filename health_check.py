#!/usr/bin/env python3
"""
Health check for the Gemini / Vertex AI integration.

Runs a sequence of lightweight probes and prints a pass/fail summary.
Exit code 0 means all checks passed; non-zero means at least one failed.

Usage
-----
    python health_check.py
    python health_check.py --config path/to/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import textwrap
import time
import warnings
from typing import Callable, List, Tuple

# Suppress Vertex AI SDK deprecation warning for Generative Models
# (Scheduled removal: June 24, 2026)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*This feature is deprecated as of June 24, 2025.*",
)

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s  %(name)s  %(message)s",
)

# Colour helpers (falls back to plain text on terminals that don't support ANSI)
_USE_COLOUR = sys.stdout.isatty()
_GREEN = "\033[32m" if _USE_COLOUR else ""
_RED   = "\033[31m" if _USE_COLOUR else ""
_CYAN  = "\033[36m" if _USE_COLOUR else ""
_RESET = "\033[0m"  if _USE_COLOUR else ""

PASS = f"{_GREEN}PASS{_RESET}"
FAIL = f"{_RED}FAIL{_RESET}"

# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_config_file(config_path: str) -> Tuple[bool, str]:
    """Verify config.yaml exists and has required sections."""
    import yaml

    if not os.path.exists(config_path):
        return False, f"Config file not found: '{config_path}'"

    try:
        with open(config_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
    except Exception as exc:  # noqa: BLE001
        return False, f"Failed to parse YAML: {exc}"

    if not cfg or not isinstance(cfg, dict):
        return False, "Config file is empty or not valid YAML"

    missing = [s for s in ("gcp", "gemini", "paths") if s not in cfg]
    if missing:
        return False, f"Missing config sections: {missing}"

    gcp = cfg.get("gcp", {})
    missing_keys = [k for k in ("project_id", "region") if k not in gcp]
    if missing_keys:
        return False, f"Missing [gcp] keys: {missing_keys}"

    return True, (
        f"project={gcp['project_id']}, "
        f"model={cfg.get('gemini', {}).get('model', '?')}"
    )


def check_credentials(config_path: str) -> Tuple[bool, str]:
    """Verify credentials file exists and is a valid service-account JSON."""
    import json
    import yaml

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cred_path = cfg.get("gcp", {}).get("credentials_path", "")

    if not cred_path:
        return False, "credentials_path not set in gcp config section."
    if not os.path.exists(cred_path):
        return False, f"Credentials file not found: '{cred_path}'"

    with open(cred_path, "r", encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            return False, f"Invalid JSON in credentials file: {exc}"

    acc_type = data.get("type", "unknown")
    client_email = data.get("client_email", "unknown")
    if acc_type != "service_account":
        return False, f"Expected type=service_account, got '{acc_type}'"

    return True, f"type={acc_type}, email={client_email}"


def check_vertex_init(config_path: str) -> Tuple[bool, str]:
    """Attempt to initialise the Vertex AI SDK."""
    try:
        # Ensure src package is importable when running from repo root
        repo_root = os.path.dirname(os.path.abspath(__file__))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from src.gemini_client import GeminiClient  # noqa: F401
        client = GeminiClient(config_path=config_path)
        return True, f"model={client._model_name}"
    except ImportError as exc:
        return False, (
            f"Import error — is 'google-cloud-aiplatform' installed? ({exc})"
        )
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def check_generate(config_path: str) -> Tuple[bool, str]:
    """Send a minimal prompt to Gemini and verify a non-empty response."""
    try:
        repo_root = os.path.dirname(os.path.abspath(__file__))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        from src.gemini_client import GeminiClient

        client = GeminiClient(config_path=config_path)
        t0 = time.monotonic()
        response = client.generate(
            prompt="Reply with exactly the word: HEALTHY",
            max_output_tokens=20,
        )
        elapsed = time.monotonic() - t0

        if not response or not response.strip():
            return False, "Empty response received."

        preview = textwrap.shorten(response.strip(), width=60)
        return True, f"response='{preview}' ({elapsed:.1f}s)"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def check_grounded_search(config_path: str) -> Tuple[bool, str]:
    """Send a minimal grounded-search query and verify a non-empty response."""
    # COMMENTED OUT: Grounded search not required for health check
    # try:
    #     repo_root = os.path.dirname(os.path.abspath(__file__))
    #     if repo_root not in sys.path:
    #         sys.path.insert(0, repo_root)
    #
    #     from src.gemini_client import GeminiClient
    #
    #     client = GeminiClient(config_path=config_path)
    #     t0 = time.monotonic()
    #     response = client.grounded_search(
    #         "What is the OFAC Specially Designated Nationals list?"
    #     )
    #     elapsed = time.monotonic() - t0
    #
    #     if not response or not response.strip():
    #         return False, "Empty response received."
    #
    #     preview = textwrap.shorten(response.strip(), width=60)
    #     return True, f"response='{preview}' ({elapsed:.1f}s)"
    # except Exception as exc:  # noqa: BLE001
    #     return False, str(exc)
    pass


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_checks(config_path: str, skip_llm: bool = False) -> int:
    """Run all health checks and print a formatted summary.

    Returns
    -------
    int
        Number of failed checks (0 = all passed).
    """
    checks: List[Tuple[str, Callable]] = [
        ("Config file",      lambda: check_config_file(config_path)),
        ("Credentials file", lambda: check_credentials(config_path)),
        ("Vertex AI init",   lambda: check_vertex_init(config_path)),
    ]

    if not skip_llm:
        checks += [
            ("Gemini generate()",        lambda: check_generate(config_path)),
            # COMMENTED OUT: Grounded search not required for health check
            # ("Gemini grounded_search()", lambda: check_grounded_search(config_path)),
        ]

    width = max(len(name) for name, _ in checks) + 2
    failures = 0

    print(f"\n{_CYAN}=== Gemini / Vertex AI Health Check ==={_RESET}\n")

    for name, fn in checks:
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, f"Unexpected error: {exc}"

        status = PASS if ok else FAIL
        label = f"{name:<{width}}"
        print(f"  {status}  {label} {detail}")
        if not ok:
            failures += 1

    total = len(checks)
    passed = total - failures
    colour = _GREEN if failures == 0 else _RED
    print(f"\n  {colour}{passed}/{total} checks passed.{_RESET}\n")
    return failures


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Gemini / Vertex AI health checks for this repository.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to the YAML config file (default: config.yaml).",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip the live LLM calls (generate / grounded_search). "
             "Only checks config and credentials.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    failures = run_checks(config_path=args.config, skip_llm=args.skip_llm)
    sys.exit(min(failures, 1))
