import html
import re

def clean_records(text):
    if text is None or str(text).lower() in ["n/a", "none", "null", ""]:
        return None
    
    decoded = html.unescape(str(text))
    clean = re.sub(r'<[^>]*>', '', decoded).strip()
    
    if len(clean) < 10 or "<" in clean or ">" in clean:
        return None
    return clean