# src/features.py
import math, re
from urllib.parse import urlparse
import pandas as pd
import tldextract

SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "secure", "account", "update",
    "bank", "confirm", "password", "pay", "webscr",
]
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")

def shannon_entropy(s):
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())

def extract_features(url):
    url = str(url)
    u = url.lower()
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = parsed.hostname or ""
    path = parsed.path or ""
    query = parsed.query or ""
    ext = tldextract.extract(url)
    digits = sum(ch.isdigit() for ch in url)

    return {
        "url_length":      len(url),
        "host_length":     len(host),
        "path_length":     len(path),
        "num_dots":        url.count("."),
        "num_hyphens":     url.count("-"),
        "num_slashes":     url.count("/"),
        "num_digits":      digits,
        "num_at":          url.count("@"),
        "num_question":    url.count("?"),
        "num_percent":     url.count("%"),
        "num_params":      len([p for p in query.split("&") if p]) if query else 0,
        "digit_ratio":     digits / len(url) if url else 0.0,
        "subdomain_depth": len([p for p in ext.subdomain.split(".") if p]) if ext.subdomain else 0,
        "host_is_ip":      int(bool(IP_RE.match(host))),
        "has_at":          int("@" in url),
        "has_https":       int(parsed.scheme == "https"),
        "has_punycode":    int("xn--" in u),
        "tld_length":      len(ext.suffix),
        "is_common_tld":   int(ext.suffix in {"com", "org", "net", "edu", "gov"}),
        "suspicious_words": sum(w in u for w in SUSPICIOUS_WORDS),
        "url_entropy":     shannon_entropy(url),
    }

FEATURE_NAMES = list(extract_features("http://example.com").keys())

def build_feature_frame(urls):
    return pd.DataFrame([extract_features(u) for u in urls], columns=FEATURE_NAMES)