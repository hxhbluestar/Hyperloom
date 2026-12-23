"""Windows overlay for AMD Hyperloom. Keep the published wheel intact."""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WHEEL = ROOT / "vendor" / "hyperloom_inference_optimizer-1.3.0-py3-none-any.whl"
SHA = "fe1f0d703126f20e9f679793b57635ab0486e8c6fba46a302ced20e637c05b15"
if not WHEEL.exists() or hashlib.sha256(WHEEL.read_bytes()).hexdigest() != SHA:
    raise ImportError("Hyperloom 1.3.0 wheel missing or SHA256 mismatch")
sys.path.insert(0, str(WHEEL))
__path__.append(str(WHEEL / "hyperloom"))
