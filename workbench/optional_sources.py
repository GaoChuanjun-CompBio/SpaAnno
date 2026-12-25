"""Read-only integrity checks for separately installed author archives."""
import hashlib, os, json,sys,tokenize
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SRC=Path(os.environ.get("SPAANNO_SOURCES") or ROOT.parent/'optional'/'sources')
DETAILS=json.loads((ROOT/"verified_sources.json").read_text(encoding="utf8"))
def verified(name):
    home=SRC/name
    for rel,hashcode in DETAILS[name]['files'].items():
        dest=home/rel
        if (not dest.is_file() or dest.is_symlink() or not dest.resolve().is_relative_to(home.resolve()) or
           hashlib.sha256(dest.read_bytes()).hexdigest()!=hashcode):
            raise ValueError(f'{name}: missing or mismatched {rel}. Install the specified release from OPTIONAL.md.')
    return home
def activate(name):
    path=verified(name)
    sys.path.insert(0,str(path))
    return DETAILS[name]['sha256']
