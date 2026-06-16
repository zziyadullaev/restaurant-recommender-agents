"""
Module 7 Exercise: Deployment — Dockerfile Creation and Docker Compose Usage

This exercise demonstrates how the Restaurant Recommender is containerized and
orchestrated using Docker and Docker Compose. Rather than building a toy example,
we work with the project's actual deployment configuration and extend it.

Prerequisites:
    - Docker and Docker Compose installed (Docker Desktop or Docker Engine + CLI plugin)
    - A valid .env file at the project root (copy from .env.example and fill in keys)

Topics Covered:
    - Building multi-stage Docker images
    - Running multi-service architectures with docker-compose
    - Environment configuration and secrets injection
    - Health checks, volumes, and service dependencies
    - Development vs. production configuration patterns
"""

import subprocess
import sys
import os
from pathlib import Path
from textwrap import dedent

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DOCKERFILE_PATH = PROJECT_ROOT / "Dockerfile"
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yml"
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"
ENV_PATH = PROJECT_ROOT / ".env"


# ---------------------------------------------------------------------------
# Part 1: Analyzing the Dockerfile (Multi-Stage Build)
# ---------------------------------------------------------------------------

def analyze_dockerfile() -> dict:
    """
    Parse and analyze the project's Dockerfile structure.

    Demonstrates understanding of multi-stage builds by identifying:
    - Build stages and their purposes
    - Layer ordering for cache optimization
    - Security considerations (base image, exposed ports)

    Returns:
        Dictionary containing Dockerfile analysis metadata.
    """
    content = DOCKERFILE_PATH.read_text(encoding="utf-8")
    lines = content.strip().splitlines()

    stages: list[dict] = []
    current_stage: dict | None = None

    for line in lines:
        stripped = line.strip()
        if stripped.upper().startswith("FROM"):
            # Parse FROM instruction: FROM image AS stage_name
            parts = stripped.split()
            image = parts[1] if len(parts) > 1 else "unknown"
            alias = parts[3] if len(parts) > 3 and parts[2].lower() == "as" else None
            current_stage = {
                "image": image,
                "alias": alias,
                "instructions": [],
            }
            stages.append(current_stage)
        elif current_stage is not None and stripped and not stripped.startswith("#"):
            current_stage["instructions"].append(stripped)

    # Identify caching strategy: requirements.txt copied before source code
    requirements_copy_idx = None
    source_copy_idx = None
    for i, line in enumerate(lines):
        if "COPY requirements" in line:
            requirements_copy_idx = i
        if "COPY src/" in line:
            source_copy_idx = i

    cache_optimized = (
        requirements_copy_idx is not None
        and source_copy_idx is not None
        and requirements_copy_idx < source_copy_idx
    )

    analysis = {
        "path": str(DOCKERFILE_PATH),
        "total_stages": len(stages),
        "stages": stages,
        "is_multi_stage": len(stages) > 1,
        "cache_optimized": cache_optimized,
        "exposed_ports": [
            line.split()[1]
            for line in lines
            if line.strip().upper().startswith("EXPOSE")
        ],
    }

    print("=" * 70)
    print("DOCKERFILE ANALYSIS")
    print("=" * 70)
    print(f"  Path: {analysis['path']}")
    print(f"  Multi-stage build: {analysis['is_multi_stage']}")
    print(f"  Number of stages: {analysis['total_stages']}")
    print(f"  Cache-optimized layer ordering: {analysis['cache_optimized']}")
    print(f"  Exposed ports: {analysis['exposed_ports']}")
    print()

    for i, stage in enumerate(stages):
        role = "Builder (dependency installation)" if stage["alias"] else "Runtime (production)"
        print(f"  Stage {i + 1}: {stage['image']}")
        print(f"    Alias: {stage['alias'] or '(none — final stage)'}")
        print(f"    Role: {role}")
        print(f"    Instructions: {len(stage['instructions'])}")
        print()

    return analysis


# ---------------------------------------------------------------------------
# Part 2: Analyzing Docker Compose (Service Orchestration)
# ---------------------------------------------------------------------------

def analyze_compose() -> dict:
    """
    Parse and analyze the project's docker-compose.yml configuration.

    Demonstrates understanding of:
    - Multi-service architecture (API + UI)
    - Service dependencies and health checks
    - Volume management for stateful data (ChromaDB)
    - Environment injection via env_file
    - Port mappings and networking

    Returns:
        Dictionary containing compose configuration analysis.
    """
    # We parse the YAML manually to avoid requiring pyyaml as a dependency
    # for this educational exercise. In practice, use `yaml.safe_load()`.
    content = COMPOSE_PATH.read_text(encoding="utf-8")

    # Extract key architectural decisions from the compose file
    analysis = {
        "path": str(COMPOSE_PATH),
        "services": [],
        "volumes": [],
        "has_healthcheck": "healthcheck" in content,
        "has_depends_on": "depends_on" in content,
        "has_env_file": "env_file" in content,
        "uses_named_volumes": "volumes:" in content and "driver:" in content,
    }

    # Identify services
    in_services = False
    current_indent = 0
    for line in content.splitlines():
        if line.strip() == "services:":
            in_services = True
            continue
        if in_services and line and not line.startswith(" ") and not line.startswith("\t"):
            in_services = False
        if in_services and line.startswith("  ") and not line.startswith("    "):
            service_name = line.strip().rstrip(":")
            if service_name:
                analysis["services"].append(service_name)

    # Identify top-level volumes
    in_volumes = False
    for line in content.splitlines():
        if line.strip() == "volumes:" and not line.startswith(" "):
            # Distinguish top-level volumes from service-level volumes
            in_volumes = True
            continue
        if in_volumes and line and not line.startswith(" "):
            in_volumes = False
        if in_volumes and line.startswith("  ") and not line.startswith("    "):
            vol_name = line.strip().rstrip(":")
            if vol_name:
                analysis["volumes"].append(vol_name)

    print("=" * 70)
    print("DOCKER COMPOSE ANALYSIS")
    print("=" * 70)
    print(f"  Path: {analysis['path']}")
    print(f"  Services: {analysis['services']}")
    print(f"  Named volumes: {analysis['volumes']}")
    print(f"  Health checks configured: {analysis['has_healthcheck']}")
    print(f"  Service dependencies: {analysis['has_depends_on']}")
    print(f"  Environment via env_file: {analysis['has_env_file']}")
    print()
    print("  Architecture:")
    print("    ┌────────────────┐      ┌────────────────┐")
    print("    │  Streamlit UI  │─────▶│  FastAPI API   │")
    print("    │  (port 8501)   │      │  (port 8000)   │")
    print("    └────────────────┘      └───────┬────────┘")
    print("                                    │")
    print("                            ┌───────┴────────┐")
    print("                            │  ChromaDB Vol  │")
    print("                            │  (persistent)  │")
    print("                            └────────────────┘")
    print()
    print("  Service Dependency Chain:")
    print("    ui ──(depends_on: service_healthy)──▶ api")
    print("    api ──(healthcheck: /health)──▶ ready to serve")
    print()

    return analysis


# ---------------------------------------------------------------------------
# Part 3: Environment Configuration Validation
# ---------------------------------------------------------------------------

def validate_environment() -> dict:
    """
    Validate that environment configuration is properly set up for deployment.

    Checks:
    - .env.example exists and documents all required variables
    - .env file exists (or warns if missing)
    - Required variables are present
    - Secrets are not accidentally exposed in source-controlled files

    Returns:
        Dictionary containing environment validation results.
    """
    results = {
        "env_example_exists": ENV_EXAMPLE_PATH.exists(),
        "env_file_exists": ENV_PATH.exists(),
        "required_vars": [],
        "optional_vars": [],
        "warnings": [],
    }

    # Parse .env.example to identify documented variables
    if results["env_example_exists"]:
        content = ENV_EXAMPLE_PATH.read_text(encoding="utf-8")
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                key = key.strip()
                # Variables with placeholder values are required
                is_placeholder = "your-" in value or "here" in value
                if is_placeholder:
                    results["required_vars"].append(key)
                else:
                    results["optional_vars"].append(key)

    # Validate .env file if it exists
    if results["env_file_exists"]:
        env_content = ENV_PATH.read_text(encoding="utf-8")
        env_vars = {}
        for line in env_content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, value = line.split("=", 1)
                env_vars[key.strip()] = value.strip()

        # Check that required vars have real values
        for var in results["required_vars"]:
            if var not in env_vars:
                results["warnings"].append(f"Missing required variable: {var}")
            elif "your-" in env_vars[var] or "here" in env_vars[var]:
                results["warnings"].append(
                    f"Variable {var} still has placeholder value"
                )
    else:
        results["warnings"].append(
            ".env file not found — copy .env.example to .env and fill in real values"
        )

    # Security check: ensure .env is gitignored
    gitignore_path = PROJECT_ROOT / ".gitignore"
    if gitignore_path.exists():
        gitignore_content = gitignore_path.read_text(encoding="utf-8")
        if ".env" not in gitignore_content:
            results["warnings"].append(
                "SECURITY: .env is not listed in .gitignore — secrets may be committed!"
            )

    print("=" * 70)
    print("ENVIRONMENT CONFIGURATION VALIDATION")
    print("=" * 70)
    print(f"  .env.example exists: {results['env_example_exists']}")
    print(f"  .env file exists: {results['env_file_exists']}")
    print()
    print(f"  Required variables (need real values):")
    for var in results["required_vars"]:
        print(f"    • {var}")
    print()
    print(f"  Optional variables (have sensible defaults):")
    for var in results["optional_vars"]:
        print(f"    • {var}")
    print()

    if results["warnings"]:
        print("  ⚠️  Warnings:")
        for warning in results["warnings"]:
            print(f"    • {warning}")
    else:
        print("  ✅ All environment checks passed")
    print()

    return results


# ---------------------------------------------------------------------------
# Part 4: Docker Commands Reference — Build, Run, Manage
# ---------------------------------------------------------------------------

def print_deployment_commands():
    """
    Print the essential Docker and Docker Compose commands for deploying
    the Restaurant Recommender.

    These commands demonstrate the full deployment lifecycle:
    build → run → verify → monitor → teardown.
    """
    print("=" * 70)
    print("DEPLOYMENT COMMANDS REFERENCE")
    print("=" * 70)
    print()
    print("─── Building ───────────────────────────────────────────────────────")
    print()
    print("  # Build all services defined in docker-compose.yml")
    print("  docker-compose build")
    print()
    print("  # Build with no cache (clean rebuild)")
    print("  docker-compose build --no-cache")
    print()
    print("  # Build a specific service only")
    print("  docker-compose build api")
    print()
    print("─── Running ────────────────────────────────────────────────────────")
    print()
    print("  # Start all services in detached mode")
    print("  docker-compose up -d")
    print()
    print("  # Start with build (rebuild images before starting)")
    print("  docker-compose up -d --build")
    print()
    print("  # Start only the API service (and its dependencies)")
    print("  docker-compose up -d api")
    print()
    print("  # View logs across all services")
    print("  docker-compose logs -f")
    print()
    print("  # View logs for a specific service")
    print("  docker-compose logs -f api")
    print()
    print("─── Verifying ──────────────────────────────────────────────────────")
    print()
    print("  # Check service status and health")
    print("  docker-compose ps")
    print()
    print("  # Test the API health endpoint")
    print("  curl http://localhost:8000/health")
    print()
    print("  # Test a recommendation request")
    print('  curl -X POST http://localhost:8000/api/v1/recommend \\')
    print('    -H "Content-Type: application/json" \\')
    print('    -d \'{"query": "Best Italian near downtown"}\'')
    print()
    print("  # Access the Streamlit UI")
    print("  # Open http://localhost:8501 in your browser")
    print()
    print("─── Monitoring ─────────────────────────────────────────────────────")
    print()
    print("  # Resource usage per container")
    print("  docker stats")
    print()
    print("  # Inspect a specific container")
    print("  docker-compose exec api sh -c 'ps aux'")
    print()
    print("  # Check volume disk usage")
    print("  docker system df -v")
    print()
    print("─── Teardown ───────────────────────────────────────────────────────")
    print()
    print("  # Stop all services (preserves volumes)")
    print("  docker-compose down")
    print()
    print("  # Stop and remove volumes (⚠️  deletes ChromaDB data)")
    print("  docker-compose down --volumes")
    print()
    print("  # Remove built images as well")
    print("  docker-compose down --rmi local")
    print()


# ---------------------------------------------------------------------------
# Part 5: Generating a Production-Ready Docker Compose Override
# ---------------------------------------------------------------------------

def generate_production_compose() -> str:
    """
    Generate a production docker-compose override file demonstrating
    production-specific configuration.

    This overlay adds:
    - Resource limits (memory/CPU)
    - Restart policies
    - Multiple uvicorn workers
    - Structured logging
    - No source volume mounts

    Returns:
        The generated YAML content as a string.
    """
    production_compose = dedent("""\
        # docker-compose.prod.yml
        # Usage: docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d
        #
        # This overlay applies production-specific settings on top of the base compose file.

        version: "3.8"

        services:
          api:
            restart: unless-stopped
            command:
              - "uvicorn"
              - "src.main:app"
              - "--host"
              - "0.0.0.0"
              - "--port"
              - "8000"
              - "--workers"
              - "4"
              - "--log-level"
              - "warning"
            deploy:
              resources:
                limits:
                  memory: 2G
                  cpus: "1.5"
                reservations:
                  memory: 512M
                  cpus: "0.5"
            environment:
              - LOG_LEVEL=warning
              - LANGCHAIN_TRACING_V2=true

          ui:
            restart: on-failure
            deploy:
              resources:
                limits:
                  memory: 512M
                  cpus: "0.5"
                reservations:
                  memory: 128M
                  cpus: "0.25"
    """)

    print("=" * 70)
    print("GENERATED: docker-compose.prod.yml")
    print("=" * 70)
    print()
    print(production_compose)
    print()
    print("  Usage:")
    print("    docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d")
    print()
    print("  This layers production settings (resource limits, restart policies,")
    print("  multiple workers) on top of the base configuration without modifying it.")
    print()

    return production_compose


# ---------------------------------------------------------------------------
# Part 6: Generating a Development Docker Compose Override
# ---------------------------------------------------------------------------

def generate_development_compose() -> str:
    """
    Generate a development docker-compose override file with hot-reload
    and debug-friendly settings.

    Returns:
        The generated YAML content as a string.
    """
    dev_compose = dedent("""\
        # docker-compose.override.yml
        # Automatically loaded by docker-compose alongside docker-compose.yml.
        # Provides development-specific configuration: hot-reload, debug logging.

        version: "3.8"

        services:
          api:
            volumes:
              - ./src:/app/src        # Hot-reload: source changes reflected immediately
              - ./data:/app/data      # Data changes reflected immediately
            command:
              - "uvicorn"
              - "src.main:app"
              - "--host"
              - "0.0.0.0"
              - "--port"
              - "8000"
              - "--reload"            # Auto-restart on file changes
              - "--log-level"
              - "debug"
            environment:
              - LOG_LEVEL=debug
              - LANGCHAIN_TRACING_V2=true

          ui:
            volumes:
              - ./src:/app/src        # Hot-reload for Streamlit too
            environment:
              - STREAMLIT_SERVER_RUN_ON_SAVE=true
    """)

    print("=" * 70)
    print("GENERATED: docker-compose.override.yml (development)")
    print("=" * 70)
    print()
    print(dev_compose)
    print()
    print("  docker-compose.override.yml is automatically loaded by docker-compose.")
    print("  In development, simply run: docker-compose up")
    print("  Source changes will trigger automatic reloads in both services.")
    print()

    return dev_compose


# ---------------------------------------------------------------------------
# Part 7: Docker Image Build Verification (dry-run analysis)
# ---------------------------------------------------------------------------

def verify_build_context() -> dict:
    """
    Verify the Docker build context — check that all files referenced in the
    Dockerfile exist and that a .dockerignore is properly configured.

    Returns:
        Dictionary with verification results.
    """
    results = {
        "dockerfile_exists": DOCKERFILE_PATH.exists(),
        "compose_exists": COMPOSE_PATH.exists(),
        "required_files": {},
        "dockerignore_exists": (PROJECT_ROOT / ".dockerignore").exists(),
        "recommendations": [],
    }

    # Check files referenced in COPY instructions
    required_paths = [
        ("requirements.txt", PROJECT_ROOT / "requirements.txt"),
        ("src/", PROJECT_ROOT / "src"),
        ("data/", PROJECT_ROOT / "data"),
    ]

    for label, path in required_paths:
        exists = path.exists()
        results["required_files"][label] = exists
        if not exists:
            results["recommendations"].append(
                f"Missing: {label} — referenced in Dockerfile but not found"
            )

    # Check for .dockerignore
    if not results["dockerignore_exists"]:
        results["recommendations"].append(
            "Create a .dockerignore to exclude __pycache__, .env, .git, "
            "chroma_db/, .pytest_cache/, and other non-essential files from "
            "the build context"
        )

    print("=" * 70)
    print("BUILD CONTEXT VERIFICATION")
    print("=" * 70)
    print(f"  Dockerfile: {'✅' if results['dockerfile_exists'] else '❌'}")
    print(f"  docker-compose.yml: {'✅' if results['compose_exists'] else '❌'}")
    print(f"  .dockerignore: {'✅' if results['dockerignore_exists'] else '⚠️  Missing'}")
    print()
    print("  Files referenced in Dockerfile:")
    for label, exists in results["required_files"].items():
        status = "✅" if exists else "❌"
        print(f"    {status} {label}")
    print()

    if results["recommendations"]:
        print("  Recommendations:")
        for rec in results["recommendations"]:
            print(f"    • {rec}")
    else:
        print("  ✅ Build context is complete and properly configured")
    print()

    return results


# ---------------------------------------------------------------------------
# Part 8: LangSmith Integration in Deployment
# ---------------------------------------------------------------------------

def demonstrate_langsmith_deployment_config():
    """
    Show how LangSmith observability is configured for deployed containers.

    LangSmith integration requires specific environment variables to be
    present at container runtime. This function demonstrates:
    - Required variables for tracing
    - How container environment maps to LangSmith configuration
    - Project naming conventions for different environments
    """
    print("=" * 70)
    print("LANGSMITH DEPLOYMENT CONFIGURATION")
    print("=" * 70)
    print()
    print("  LangSmith requires these environment variables at runtime:")
    print()
    print("  ┌─────────────────────────┬──────────────────────────────────────┐")
    print("  │ Variable                │ Purpose                              │")
    print("  ├─────────────────────────┼──────────────────────────────────────┤")
    print("  │ LANGCHAIN_TRACING_V2    │ Enable/disable tracing (true/false)  │")
    print("  │ LANGCHAIN_API_KEY       │ LangSmith API authentication         │")
    print("  │ LANGCHAIN_PROJECT       │ Project name for trace grouping      │")
    print("  └─────────────────────────┴──────────────────────────────────────┘")
    print()
    print("  Environment-specific project naming:")
    print("    • Development: LANGCHAIN_PROJECT=restaurant-recommender-dev")
    print("    • Staging:     LANGCHAIN_PROJECT=restaurant-recommender-staging")
    print("    • Production:  LANGCHAIN_PROJECT=restaurant-recommender-prod")
    print()
    print("  This separation ensures traces from different environments don't")
    print("  intermingle, enabling clean filtering and analysis in the LangSmith UI.")
    print()
    print("  To disable tracing in testing (avoids API calls during CI):")
    print("    LANGCHAIN_TRACING_V2=false")
    print()


# ---------------------------------------------------------------------------
# Main — Run All Exercises
# ---------------------------------------------------------------------------

def main():
    """
    Execute all deployment exercises sequentially.

    This provides a complete walkthrough of the project's deployment
    configuration, from Dockerfile analysis through production-ready
    compose overlays.
    """
    print()
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║  Module 7: Deployment Exercise — Restaurant Recommender            ║")
    print("╠══════════════════════════════════════════════════════════════════════╣")
    print("║  This exercise analyzes and extends the project's Docker-based     ║")
    print("║  deployment configuration. No containers are started — this is a   ║")
    print("║  dry-run analysis demonstrating deployment concepts.               ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print()

    # Part 1: Dockerfile analysis
    analyze_dockerfile()

    # Part 2: Docker Compose analysis
    analyze_compose()

    # Part 3: Environment validation
    validate_environment()

    # Part 4: Command reference
    print_deployment_commands()

    # Part 5: Production compose overlay
    generate_production_compose()

    # Part 6: Development compose overlay
    generate_development_compose()

    # Part 7: Build context verification
    verify_build_context()

    # Part 8: LangSmith deployment config
    demonstrate_langsmith_deployment_config()

    print("=" * 70)
    print("EXERCISE COMPLETE")
    print("=" * 70)
    print()
    print("  Next steps to actually deploy:")
    print("    1. Copy .env.example to .env and fill in real API keys")
    print("    2. Run: docker-compose build")
    print("    3. Run: docker-compose up -d")
    print("    4. Verify: curl http://localhost:8000/health")
    print("    5. Open: http://localhost:8501 (Streamlit UI)")
    print()
    print("  For production deployment:")
    print("    docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d")
    print()


if __name__ == "__main__":
    main()
