#!/usr/bin/env bash
set -euo pipefail
case "${1:-help}" in
    help|--help|-h)
        printf '%s\n' 'Micromouse mapless research — Stage A repository preparation.' 'No mapless trainer is implemented yet. Read AGENTS.md and PLAN.md; proceed with Stage B.' 'Historical execution: separate checkout of archive/pre-mapless-2026-11-29.'
        ;;
    *)
        printf '%s\n' 'Mapless entrypoint not implemented. Legacy execution is disabled on this branch.' 'Read PLAN.md; historical commands belong on the archive branch.' >&2
        exit 2
        ;;
esac
