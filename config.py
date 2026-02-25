"""Конфигурация приложения"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

RESEARCHER_MODEL = "openai/gpt-oss-120b:free"
PERSONA_MODEL = "meta-llama/llama-3.3-70b-instruct:free"
ANALYST_MODEL = "mistralai/mistral-small-3.1-24b-instruct:free"

# Настройки OpenRouter
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Настройки пайплайна
MAX_RESEARCHER_RETRIES = 2
LOW_CONFIDENCE_THRESHOLD = 40
