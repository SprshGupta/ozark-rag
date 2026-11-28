from app.config.config import AppConfig


import re

from app.services.llm.prompts.prompts import Prompts



import re

def elevate_system_prompt(
    provider: str = "openai",
    custom_prompt: str = None
) -> str:
    if not custom_prompt or custom_prompt.strip() == AppConfig.DEFAULT_SYSTEM_PROMPT:
        return Prompts().get_prompts(provider=provider)["base_system_prompt"]

    base_system_prompt = Prompts().get_prompts(provider=provider)["base_system_prompt"]

    user_prompt_clean = custom_prompt.strip()
    lower_prompt = user_prompt_clean.lower()

    constraints = []
    overrides = []

    # --- LENGTH STYLE KEYWORDS ---
    short_keywords = ["brief", "concise", "compact", "succinct", "minimal", "crisp", "short"]
    medium_keywords = ["moderate", "standard", "balanced", "mid-length", "average", "typical", "medium"]
    long_keywords = ["long", "extended", "elaborate", "detailed", "expansive", "comprehensive", "lengthy"]

    # --- STEP 1: Extract constraints ---

    # Word-based constraints (existing logic)
    min_word_match = re.search(r'(?:minimum|min|at least)\s+(\d+)\s*words?', lower_prompt)
    max_word_match = re.search(r'(?:maximum|max|at most|no more than|up to)\s+(\d+)\s*words?', lower_prompt)
    plain_word_match = re.search(r'(\d+)\s*words?', lower_prompt)

    if min_word_match:
        limit = min_word_match.group(1)
        constraints.append(f"- MIN LENGTH: Response MUST be at least {limit} words.")
        overrides.append("LENGTH")
    elif max_word_match:
        limit = max_word_match.group(1)
        constraints.append(f"- MAX LENGTH: Response MUST NOT exceed {limit} words.")
        overrides.append("LENGTH")
    elif plain_word_match:
        limit = plain_word_match.group(1)
        constraints.append(f"- MAX LENGTH: Response MUST NOT exceed {limit} words.")
        overrides.append("LENGTH")

    # --- STYLE LENGTH DETECTION (UPDATED) ---
    if any(word in lower_prompt for word in short_keywords):
        constraints.append("- STYLE: Keep response short and concise. MAX LENGTH: Response MUST NOT exceed 100 words.")
        overrides.append("LENGTH")

    elif any(word in lower_prompt for word in medium_keywords):
        constraints.append("- STYLE: Provide a balanced, moderately detailed response. LENGTH: Response should be between 150 and 300 words.")
        overrides.append("LENGTH")

    elif any(word in lower_prompt for word in long_keywords):
        constraints.append("- STYLE: Provide a long, detailed, and comprehensive response. MIN LENGTH: Response MUST be at least 400 words.")
        overrides.append("LENGTH")

    # --- TONE (unchanged) ---
    if "conversational" in lower_prompt:
        constraints.append("- TONE: Use a conversational tone.")
        overrides.append("TONE")
    if "formal" in lower_prompt:
        constraints.append("- TONE: Use a strictly formal tone.")
        overrides.append("TONE")
    if "joke" in lower_prompt or "humor" in lower_prompt:
        constraints.append("- TONE: Include humor in every response.")
        overrides.append("TONE")

    # --- FORMAT (unchanged) ---
    if "bullet" in lower_prompt:
        constraints.append("- FORMAT: Use only bullet points FOR THE MAIN ANSWER CONTENT.")
        overrides.append("STRUCTURE")
    if "paragraph" in lower_prompt:
        constraints.append("- FORMAT: Write the main answer as a paragraph.")
        overrides.append("STRUCTURE")
    if "step" in lower_prompt:
        constraints.append("- FORMAT: Use numbered steps FOR THE MAIN ANSWER CONTENT.")
        overrides.append("STRUCTURE")

    # --- STEP 2: Build elevated block (unchanged) ---
    elevated_block = (
        "🚨 HIGHEST PRIORITY - USER SYSTEM PROMPT:\n"
        f"{user_prompt_clean}\n\n"
    )

    if constraints:
        elevated_block += "🔒 ENFORCED CONSTRAINTS:\n"
        elevated_block += "\n".join(constraints) + "\n\n"

    if overrides:
        elevated_block += (
            "⚠️ USER OVERRIDE RULE:\n"
            f"Override categories: {', '.join(set(overrides))}\n"
            "Follow user instructions over base prompt for these.\n\n"
        )

    elevated_block += (
        "⚠️ PRIORITY ORDER:\n"
        "1. User system prompt\n"
        "2. Derived constraints\n"
        "3. Base system prompt\n\n"
    )

    # --- STEP 3: Adapt base prompt ---
    modified_base = base_system_prompt

    if "STRUCTURE" in overrides:
        modified_base = modified_base.replace(
            "You MUST use a clear hierarchical structure with headings, sub-headings, and bullet points",
            "Use structured formatting unless overridden by user instructions"
        )

    if "LENGTH" in overrides:
        modified_base = modified_base.replace(
            "- SHORT LENGTH: Keep responses SHORT and concise.",
            "- LENGTH: Follow user-defined length strictly."
        )

    return elevated_block + modified_base