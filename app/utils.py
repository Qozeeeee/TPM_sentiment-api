import re

def clean_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r'(https?://\S+|www\.\S+)', ' ', s)
    s = re.sub(r'[@#]\w+|\S+@\S+\.\S+', ' ', s)
    s = re.sub(r"[^0-9a-zA-Záàâäãåçéèêëíìîïñóòôöõúùûü’'\.\,\!\?\s]", " ", s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s
