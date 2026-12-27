FROM condaforge/miniforge3:24.7.1-0

LABEL org.opencontainers.image.title="PepPilot Scientific Worker & MCP Sandbox" \
      org.opencontainers.image.description="Reproducible atomistic peptide, macrocycle & bicyclic discovery container (RDKit, OpenMM, AmberTools, xTB, AutoDock Vina, BioPython, PepPilot MCP)" \
      org.opencontainers.image.licenses="MIT"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl ca-certificates procps tini \
    && rm -rf /var/lib/apt/lists/*

# Pin reproducible scientific conda-forge stack for PepPilot worker & validators
RUN mamba create -y -n peppilot \
    python=3.11 \
    rdkit=2025.09.* \
    openmm=8.1.* \
    ambertools=23.* \
    xtb=6.7.* \
    vina=1.2.* \
    openbabel=3.1.* \
    biopython=1.84 \
    numpy=1.26.* \
    scipy=1.13.* \
    pydantic=2.* \
    pyyaml=6.* \
    pytest=8.* \
    && mamba clean -afy

ENV PATH="/opt/conda/envs/peppilot/bin:${PATH}" \
    CONDA_DEFAULT_ENV=peppilot

WORKDIR /workspace/peppilot
COPY pyproject.toml setup.py README.md AGENTS.md ./
COPY src ./src
COPY tools ./tools
COPY skills ./skills
COPY configs ./configs

RUN python -m pip install --no-deps -e .

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["peppilot", "doctor"]
