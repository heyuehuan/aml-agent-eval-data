"""
Gemini client for AML agent data-generation tasks.

Uses Vertex AI so that the same service-account credentials
(``cred/`` directory) are reused for all GCP services.

Typical usage
-------------
>>> from src.gemini_client import GeminiClient
>>> client = GeminiClient()                        # reads config.yaml
>>> text   = client.generate("Summarise AML risks")
>>> result = client.grounded_search("OFAC SDN list 2025 update")
"""

from __future__ import annotations

import logging
import os
import warnings
from typing import Any, Dict, Optional

import yaml

# Suppress Vertex AI SDK deprecation warning for Generative Models
# (Scheduled removal: June 24, 2026; see cloud.google.com/vertex-ai/generative-ai/docs/deprecations)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*This feature is deprecated as of June 24, 2025.*",
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token / cost tracking
# ---------------------------------------------------------------------------

# GCP Vertex AI pricing (USD per 1 M tokens, as of 2026-03-17)
_PRICING: Dict[str, Dict[str, float]] = {
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-flash":      {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro":        {"input": 1.25, "output": 10.00},
}


class TokenTracker:
    """Accumulates token usage across all GeminiClient calls."""

    def __init__(self) -> None:
        # {model_name: {"input": int, "output": int}}
        self._counts: Dict[str, Dict[str, int]] = {}

    def record(self, model_name: str, input_tokens: int, output_tokens: int) -> None:
        bucket = self._counts.setdefault(model_name, {"input": 0, "output": 0})
        bucket["input"]  += input_tokens
        bucket["output"] += output_tokens

    # ── Accessors ──────────────────────────────────────────────────────────

    @property
    def total_input(self) -> int:
        return sum(b["input"] for b in self._counts.values())

    @property
    def total_output(self) -> int:
        return sum(b["output"] for b in self._counts.values())

    @property
    def total_tokens(self) -> int:
        return self.total_input + self.total_output

    def estimated_cost_usd(self) -> float:
        """Return total estimated cost in USD based on _PRICING table."""
        cost = 0.0
        for model, counts in self._counts.items():
            # Partial model-name match (e.g. "gemini-2.5-flash" matches "gemini-2.5-flash-lite" too,
            # so we pick the longest matching key to be specific.)
            rates = self._rates_for(model)
            cost += counts["input"]  / 1_000_000 * rates["input"]
            cost += counts["output"] / 1_000_000 * rates["output"]
        return cost

    def breakdown(self) -> Dict[str, Dict[str, Any]]:
        """Return per-model breakdown with costs."""
        result: Dict[str, Dict[str, Any]] = {}
        for model, counts in self._counts.items():
            rates = self._rates_for(model)
            input_cost  = counts["input"]  / 1_000_000 * rates["input"]
            output_cost = counts["output"] / 1_000_000 * rates["output"]
            result[model] = {
                "input_tokens":  counts["input"],
                "output_tokens": counts["output"],
                "total_tokens":  counts["input"] + counts["output"],
                "input_cost_usd":  round(input_cost,  6),
                "output_cost_usd": round(output_cost, 6),
                "total_cost_usd":  round(input_cost + output_cost, 6),
                "rate_input_per_1M":  rates["input"],
                "rate_output_per_1M": rates["output"],
            }
        return result

    @staticmethod
    def _rates_for(model_name: str) -> Dict[str, float]:
        """Find the pricing entry whose key is the longest prefix of model_name."""
        candidates = [(k, v) for k, v in _PRICING.items() if model_name.startswith(k)]
        if candidates:
            return max(candidates, key=lambda t: len(t[0]))[1]
        return {"input": 0.0, "output": 0.0}  # unknown model — no cost


# Module-level shared tracker (reset by GeminiClient.reset_tracker())
_global_tracker = TokenTracker()

# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config file and return as dict."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Config file '{config_path}' not found. "
            f"Ensure config.yaml exists in the repo root."
        )
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not cfg or not isinstance(cfg, dict):
        raise ValueError(
            f"Config file '{config_path}' is empty or invalid YAML."
        )
    return cfg


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class GeminiClient:
    """Thin wrapper around Vertex AI Generative Models for AML data generation.

    Parameters
    ----------
    config_path:
        Path to the YAML ``config.yaml`` file (default: ``config.yaml``
        relative to the working directory).
    """

    def __init__(self, config_path: str = "config.yaml") -> None:
        self._cfg = _load_config(config_path)
        self._init_vertex()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_vertex(self) -> None:
        """Initialise Vertex AI using project config and service-account creds."""
        import vertexai
        from google.oauth2 import service_account

        gcp = self._cfg["gcp"]
        project_id = gcp["project_id"]
        region = gcp.get("region", "us-central1")
        cred_path = gcp.get("credentials_path", "")

        if cred_path and os.path.exists(cred_path):
            credentials = service_account.Credentials.from_service_account_file(
                cred_path,
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )
            logger.info("Loaded service-account credentials from '%s'.", cred_path)
        else:
            import google.auth
            credentials, _ = google.auth.default()
            logger.info("Using application-default credentials.")

        vertexai.init(project=project_id, location=region, credentials=credentials)

        gemini_cfg = self._cfg.get("gemini", {})
        self._model_name: str = gemini_cfg.get("model", "gemini-2.5-flash-lite")
        self._temperature: float = float(gemini_cfg.get("temperature", 0.2))
        self._max_output_tokens: int = int(gemini_cfg.get("max_output_tokens", 8192))
        self._tracker: TokenTracker = _global_tracker
        logger.info(
            "Vertex AI initialised — project=%s, region=%s, model=%s",
            project_id,
            region,
            self._model_name,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> str:
        """Generate text from Gemini without search grounding.

        Parameters
        ----------
        prompt:
            The user/task prompt to send to the model.
        system_prompt:
            Optional system instruction (sets model persona / constraints).
        temperature:
            Sampling temperature override; falls back to ``config.yaml`` value.
        max_output_tokens:
            Token-limit override; falls back to ``config.yaml`` value.

        Returns
        -------
        str
            The model's text response.
        """
        from vertexai.generative_models import GenerationConfig, GenerativeModel

        gen_config = GenerationConfig(
            temperature=temperature if temperature is not None else self._temperature,
            max_output_tokens=(
                max_output_tokens
                if max_output_tokens is not None
                else self._max_output_tokens
            ),
        )

        model = GenerativeModel(
            self._model_name,
            system_instruction=system_prompt,
        )

        logger.debug("Sending generate() request to '%s'.", self._model_name)
        response = model.generate_content(prompt, generation_config=gen_config)
        self._record_usage(self._model_name, response)
        return response.text

    def grounded_search(
        self,
        query: str,
        temperature: Optional[float] = None,
    ) -> str:
        """Query Gemini with Google Search grounding (Gemini Grounded Search).

        This corresponds to the open-search capability described in the README —
        retrieving publicly available information to support AML investigations.

        Parameters
        ----------
        query:
            The search / investigation query to send with live Google Search
            grounding enabled.
        temperature:
            Sampling temperature override.

        Returns
        -------
        str
            Model response augmented with live web search results.
        """
        from vertexai.generative_models import (
            GenerationConfig,
            GenerativeModel,
            Tool,
            grounding,
        )

        gen_config = GenerationConfig(
            temperature=temperature if temperature is not None else self._temperature,
        )

        search_tool = Tool.from_google_search_retrieval(
            grounding.GoogleSearchRetrieval()
        )

        model = GenerativeModel(self._model_name, tools=[search_tool])

        logger.debug("Sending grounded_search() request to '%s'.", self._model_name)
        response = model.generate_content(query, generation_config=gen_config)
        self._record_usage(self._model_name, response)
        return response.text

    # ------------------------------------------------------------------
    # Token tracking helpers
    # ------------------------------------------------------------------

    def _record_usage(self, model_name: str, response: Any) -> None:
        """Extract token counts from a Vertex AI response and record them."""
        try:
            meta = response.usage_metadata
            inp  = getattr(meta, "prompt_token_count",    0) or 0
            out  = getattr(meta, "candidates_token_count", 0) or 0
            self._tracker.record(model_name, inp, out)
            logger.debug(
                "Token usage — model=%s  in=%d  out=%d", model_name, inp, out
            )
        except Exception:
            pass  # never let tracking errors break generation

    @property
    def tracker(self) -> TokenTracker:
        """Return the shared TokenTracker for this client."""
        return self._tracker

    @staticmethod
    def reset_tracker() -> None:
        """Reset the module-level tracker (useful between pipeline runs)."""
        global _global_tracker
        _global_tracker = TokenTracker()

    def load_prompt(self, prompt_name: str) -> str:
        """Load a named prompt template from the prompts directory.

        Parameters
        ----------
        prompt_name:
            File stem (without extension) of a ``.txt`` file inside
            ``src/prompts/``, e.g. ``"entity_extraction"``.

        Returns
        -------
        str
            Raw prompt text that can be passed directly to :meth:`generate`.
        """
        prompts_dir = self._cfg.get("paths", {}).get("prompts_dir", "src/prompts")
        path = os.path.join(prompts_dir, f"{prompt_name}.txt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Prompt template not found: '{path}'")
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
