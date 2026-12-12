"""Public entry point for adaptive evidence-only investigation (v6, no gold)."""
from .evidence_only import (
    ACCESS_POLICY, MODE, PROTOCOL, STAGES, REQUIREMENTS, PLAN, REVIEW, ANSWER,
    JUDGE, citation_catalog, configure_runner, main_from_args, run_case,
    validate_requirements,
)


if __name__ == '__main__':
    from .evidence_guided import main
    main()
