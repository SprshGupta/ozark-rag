import re


def _fix_url(url: str) -> str:
    url = url.replace('\n', '').replace('\\n', '')    # real newlines and literal \n
    url = url.replace('\\(', '(').replace('\\)', ')')  # unescape markdown parens e.g. \(1\) -> (1)
    url = re.sub(r'\)[A-Za-z].*$', '', url)            # strip ) + text e.g. ")On..." ")The..."
    url = re.sub(r'(?<=[a-z])[A-Z].+$', '', url)       # strip sentence text after lowercase e.g. "eThe only cliffhanger..."
    return url


def pre_process_text(text: str) -> str:
    """
    Clean and normalize extracted text before chunking.

    - Converts literal \\n sequences to real newlines
    - Strips markdown image/link syntax, keeping only the clean URL
    - Fixes URLs broken across lines by html2text line wrapping
    - Unescapes markdown-escaped parentheses inside URLs e.g. \\(1\\) -> (1)
    - Removes trailing sentence text accidentally appended to URLs
    - Replaces \\n\\n with a space ONLY when it appears right after a URL
    """
    # Convert literal \n sequences to real newlines
    text = text.replace('\\n', '\n')

    # URL pattern that handles:
    #   [^()\\]       - normal chars (not parens or backslash)
    #   \\.           - backslash-escaped char e.g. \( \)
    #   \([^()]*\)    - balanced paren pair inside URL e.g. -(1) _(1)
    URL_PATTERN = r'https?://(?:[^()\\]|\\.|\([^()]*\))+'

    # Strip markdown image/link wrapper, keep alt text + clean URL
    # ![alt text](url)  ->  alt text\nurl
    # [link text](url)  ->  link text\nurl
    def _replace_markdown_link(m: re.Match) -> str:
        alt = m.group(1).replace('\n', ' ').strip()
        url = _fix_url(m.group(2))
        return f"{alt}\n{url}" if alt else url

    text = re.sub(
        r'!?\[([^\]]*)\]\((' + URL_PATTERN + r')\)',
        _replace_markdown_link,
        text
    )

    # Replace \n\n with a space only when it appears right after a URL
    # e.g. "https://...9ab3145e\n\nThe only..." -> "https://...9ab3145e The only..."
    text = re.sub(r'(https?://\S+)\n\n', r'\1 ', text)

    return text
