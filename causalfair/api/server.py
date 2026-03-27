"""FastAPI application factory for CausalFair."""

from __future__ import annotations

from fastapi import FastAPI

from causalfair.api.routes import router


def create_app() -> FastAPI:
    """Create and configure the CausalFair FastAPI application.

    Returns
    -------
    FastAPI
        Configured application ready to serve.
    """
    app = FastAPI(
        title="CausalFair API",
        description="Causal fairness auditing — detect and explain discriminatory causal pathways.",
        version="0.1.0",
    )

    app.include_router(router)

    return app
