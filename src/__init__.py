# src/__init__.py

"""
Top-level package for the Stage-1 multi-agent project.
This module also loads environment variables from the .env file.
"""

from dotenv import load_dotenv

# Load environment variables from .env at import time.
# This makes sure OPENAI_API_KEY and others are available to all submodules.
load_dotenv()
