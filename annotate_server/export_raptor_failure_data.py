"""Compatibility entry point for the consolidated current-RAG exporter.

Use manage.py build-failures --replace to export all reviewed RAG methods.
"""
from tools.export_raptor_failures import main


if __name__ == '__main__':
    main()
