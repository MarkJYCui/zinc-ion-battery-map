"""
PubChem REST PUG Client & Dynamic Chemical Exploration.
Module 1: Materials Acceleration Platform (MAP) for Zinc-Ion Batteries (ZIB).

Inspired by ChemCrow:
Portions of this code are adapted from ChemCrow:
MIT License
Copyright (c) 2023 White Laboratory
(See third_party_licenses/ChemCrow-LICENSE.txt)

Provides chemical name-to-SMILES resolution and dynamic 2D similarity searches
against the NCBI PubChem database to discover structural analogues of electrolyte additives.
"""

from collections import OrderedDict
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import List, Dict, Any, Optional, Tuple
import requests
from rdkit import Chem

logger = logging.getLogger("PubChemClient")

# Read-only curated seed cache tracked in git (NEVER mutated at runtime).
SEED_CACHE_FILE = Path(__file__).resolve().parent / "pubchem_cache.json"
CACHE_FILE = SEED_CACHE_FILE  # Backward-compatible read-only alias

_CACHE_LOCK = threading.RLock()
_CACHE_LOADED = False
_PUBCHEM_SEED_CACHE: Dict[str, str] = {}
_PUBCHEM_RUNTIME_CACHE: Dict[str, str] = {}
_PUBCHEM_LOCAL_CACHE: Dict[str, str] = {}
_NEGATIVE_CACHE: Dict[str, float] = {}
_NEGATIVE_CACHE_TTL_SECONDS = 300.0
_RUNTIME_CACHE_OVERRIDE: Optional[Path] = None

# Module-level thread-safe rate limiter (<= 4 req/s; PubChem enforces 5 req/s)
_RATE_LIMIT_LOCK = threading.Lock()
_LAST_REQUEST_MONOTONIC = 0.0

# Explicit blocklist of nanomaterials, polydisperse polymers, complex mixtures,
# aluminosilicate minerals, and elemental metals that do not correspond to a
# single well-defined small-molecule SMILES structure.
NON_SMALL_MOLECULE_BLOCKLIST = frozenset({
    # 2D / carbon nanomaterials & minerals
    "graphene",
    "graphene oxide",
    "go",
    "reduced graphene oxide",
    "rgo",
    "carbon nanotube",
    "carbon nanotubes",
    "cnt",
    "cnts",
    "mwcnt",
    "mwcnts",
    "swcnt",
    "swcnts",
    "mxene",
    "ti3c2",
    "ti3c2tx",
    "carbon dot",
    "carbon dots",
    "carbon quantum dot",
    "carbon quantum dots",
    "quantum dot",
    "quantum dots",
    "carbon black",
    "activated carbon",
    "biochar",
    "fullerene",
    "kaolinite",
    "kaolin",
    "montmorillonite",
    "bentonite",
    "zeolite",
    "nanocellulose",
    "cellulose nanocrystal",
    "cellulose nanocrystals",
    "cellulose nanofiber",
    "cellulose nanofibers",
    "chitin nanocrystal",
    "mof",
    "cof",
    "zif-8",
    # Polydisperse polymers, biopolymers & oligomeric surfactants
    "lignin",
    "lignosulfonate",
    "calcium lignosulfonate",
    "sodium lignosulfonate",
    "polyvinyl alcohol",
    "pva",
    "polyvinylpyrrolidone",
    "pvp",
    "polyacrylamide",
    "pam",
    "polyethylene glycol",
    "peg",
    "polyethylene oxide",
    "peo",
    "polypropylene glycol",
    "ppg",
    "polyacrylic acid",
    "paa",
    "sodium polyacrylate",
    "polydopamine",
    "pda",
    "polyaniline",
    "pani",
    "polypyrrole",
    "ppy",
    "pedot",
    "pedot:pss",
    "nafion",
    "pvdf",
    "ptfe",
    "polystyrene",
    "pss",
    "polyethylenimine",
    "pei",
    "pluronic",
    "pluronic f-127",
    "pluronic f127",
    "f-127",
    "f127",
    "poloxamer",
    "triton x-100",
    "triton x100",
    "octylphenol ethoxylate",
    "chitosan",
    "alginate",
    "sodium alginate",
    "hyaluronic acid",
    "carboxymethyl cellulose",
    "cmc",
    "hydroxyethyl cellulose",
    "hec",
    "hydroxypropyl methylcellulose",
    "hpmc",
    "starch",
    "dextran",
    "agar",
    "agarose",
    "gelatin",
    "pectin",
    "xanthan gum",
    "guar gum",
    "gum arabic",
    "carrageenan",
    # Bare elemental metals (soluble salts like manganese(ii) sulfate are allowed)
    "manganese",
    "zinc",
    "copper",
    "iron",
    "cobalt",
    "nickel",
    "aluminum",
    "aluminium",
    "silver",
    "gold",
    "tin",
    "bismuth",
    "indium",
})

_NON_SMALL_MOLECULE_PATTERNS = re.compile(
    r"\b(?:"
    r"graphene(?:\s+oxide)?|reduced\s+graphene\s+oxide|"
    r"carbon\s+nanotubes?|mxene|ti3c2(?:tx)?|"
    r"nanoparticles?|nanosheets?|nanowires?|nanofibers?|nanorods?|nanocrystals?|"
    r"quantum\s+dots?|carbon\s+dots?|nanocellulose|"
    r"lignin|lignosulfonate|"
    r"poly\s*\([^)]+\)|"
    r"polyvinyl\w*|polyacrylamide|polyethylene\s+(?:glycol|oxide)|"
    r"polypropylene\s+glycol|polyacrylic\s+acid|sodium\s+polyacrylate|"
    r"polydopamine|polyaniline|polypyrrole|polystyrene|polyethylenimine|"
    r"peg[-\s]?\d+|peo[-\s]?\d+|pvp[-\s]?k?\d+|pva[-\s]?\d+|"
    r"pluronic\b|poloxamer\b|triton\s+x[-\s]?\d+|octylphenol\s+ethoxylate|"
    r"chitosan|alginate|hyaluronic\s+acid|carboxymethyl\s*cellulose|"
    r"kaolinite|montmorillonite|bentonite|zeolite"
    r")\b",
    re.IGNORECASE,
)


def _normalize_blocklist_key(name: str) -> str:
    """Normalize a name for blocklist matching."""
    return re.sub(r"\s+", " ", name.strip().lower())


def is_non_small_molecule(name: str) -> bool:
    """
    Return True when ``name`` denotes a nanomaterial, polydisperse polymer,
    aluminosilicate mineral, complex surfactant mixture, or bare elemental metal
    that must NOT be coerced into a single small-molecule SMILES.
    """
    if not name or not isinstance(name, str):
        return False
    norm = _normalize_blocklist_key(name)
    if not norm:
        return False

    # Direct match on full string
    if norm in NON_SMALL_MOLECULE_BLOCKLIST:
        return True

    # Strip trailing parenthetical abbreviation and inspect both base and inner token
    m_paren = re.match(r"^(.*?)\s*\(([^()]+)\)\s*$", norm)
    if m_paren:
        base = m_paren.group(1).strip()
        inner = m_paren.group(2).strip()
        if base in NON_SMALL_MOLECULE_BLOCKLIST or inner in NON_SMALL_MOLECULE_BLOCKLIST:
            return True

    # Pattern match on nanomaterials, polymers, and oligomeric mixtures
    if _NON_SMALL_MOLECULE_PATTERNS.search(norm):
        return True

    return False


def _get_runtime_cache_path() -> Path:
    """Return the writable runtime cache path (outside the git repository)."""
    if _RUNTIME_CACHE_OVERRIDE is not None:
        return _RUNTIME_CACHE_OVERRIDE
    env_dir = os.environ.get("MAP_PUBCHEM_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir) / "pubchem_runtime_cache.json"
    return Path(tempfile.gettempdir()) / "zib_map_cache" / "pubchem_runtime_cache.json"


def reset_pubchem_cache(runtime_cache_path: Optional[Path] = None) -> None:
    """Reset in-memory PubChem caches and optionally redirect the runtime cache file (for tests)."""
    global _CACHE_LOADED, _PUBCHEM_SEED_CACHE, _PUBCHEM_RUNTIME_CACHE, _PUBCHEM_LOCAL_CACHE
    global _NEGATIVE_CACHE, _RUNTIME_CACHE_OVERRIDE
    with _CACHE_LOCK:
        _CACHE_LOADED = False
        _PUBCHEM_SEED_CACHE = {}
        _PUBCHEM_RUNTIME_CACHE = {}
        _PUBCHEM_LOCAL_CACHE = {}
        _NEGATIVE_CACHE = {}
        _RUNTIME_CACHE_OVERRIDE = Path(runtime_cache_path) if runtime_cache_path is not None else None


def _load_json_dict(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {
                str(k).lower().strip(): str(v).strip()
                for k, v in data.items()
                if isinstance(k, str) and isinstance(v, str) and v.strip()
            }
    except Exception as e:
        logger.debug(f"Could not read PubChem cache '{path}': {e}")
    return {}


def _get_pubchem_cache() -> Dict[str, str]:
    """Return merged read-only seed cache + runtime disk cache (loaded once, thread-safe)."""
    global _CACHE_LOADED, _PUBCHEM_SEED_CACHE, _PUBCHEM_RUNTIME_CACHE, _PUBCHEM_LOCAL_CACHE
    with _CACHE_LOCK:
        if not _CACHE_LOADED:
            _PUBCHEM_SEED_CACHE = _load_json_dict(SEED_CACHE_FILE)
            runtime_path = _get_runtime_cache_path()
            _PUBCHEM_RUNTIME_CACHE = _load_json_dict(runtime_path)
            _PUBCHEM_LOCAL_CACHE = {**_PUBCHEM_SEED_CACHE, **_PUBCHEM_RUNTIME_CACHE}
            _CACHE_LOADED = True
        return _PUBCHEM_LOCAL_CACHE


def _atomic_write_json(path: Path, payload: Dict[str, str]) -> None:
    """Write JSON atomically using a sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=".pubchem_cache_",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_name = tmp_f.name
            json.dump(payload, tmp_f, indent=2, sort_keys=True)
            tmp_f.flush()
            try:
                os.fsync(tmp_f.fileno())
            except OSError:
                pass
        os.replace(tmp_name, path)
    except Exception as e:
        logger.debug(f"Atomic runtime cache write failed for '{path}': {e}")
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _cache_pubchem_entry(name: str, smiles: str) -> None:
    """Persist a resolved SMILES entry strictly into the runtime cache (NEVER the git seed file)."""
    key = name.lower().strip()
    if not key or not smiles:
        return
    with _CACHE_LOCK:
        _get_pubchem_cache()
        _PUBCHEM_RUNTIME_CACHE[key] = smiles
        _PUBCHEM_LOCAL_CACHE[key] = smiles
        _NEGATIVE_CACHE.pop(key, None)
        _atomic_write_json(_get_runtime_cache_path(), dict(_PUBCHEM_RUNTIME_CACHE))


def _record_negative_hit(name: str) -> None:
    key = name.lower().strip()
    if not key:
        return
    with _CACHE_LOCK:
        _NEGATIVE_CACHE[key] = time.monotonic() + _NEGATIVE_CACHE_TTL_SECONDS


def _is_negative_cached(name: str) -> bool:
    key = name.lower().strip()
    if not key:
        return False
    with _CACHE_LOCK:
        expires_at = _NEGATIVE_CACHE.get(key)
        if expires_at is None:
            return False
        if time.monotonic() < expires_at:
            return True
        _NEGATIVE_CACHE.pop(key, None)
        return False


def is_valid_smiles(text: str) -> bool:
    """
    Validate whether a string is a chemically valid, sanitizable, non-empty SMILES.
    Rejects empty/whitespace strings, 0-atom molecules, unkekulizable rings,
    and hypervalent / unsanitizable valence errors.
    """
    if not text or not isinstance(text, str):
        return False
    cleaned = text.strip()
    if not cleaned:
        return False
    try:
        mol = Chem.MolFromSmiles(cleaned, sanitize=True)
        return mol is not None and mol.GetNumAtoms() > 0
    except Exception:
        return False


def canonicalize_smiles(smiles: str) -> Optional[str]:
    """
    Convert a chemically valid SMILES string to its canonical isomeric SMILES.
    Returns None on empty, invalid, or unsanitizable inputs (never returns raw invalid input).
    """
    if not smiles or not isinstance(smiles, str):
        return None
    cleaned = smiles.strip()
    if not cleaned:
        return None
    try:
        mol = Chem.MolFromSmiles(cleaned, sanitize=True)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def _looks_like_explicit_smiles(text: str) -> bool:
    """
    Return True only when ``text`` contains explicit SMILES structural syntax
    (bonds, branches, brackets, dots, stereochemistry, or ring closures) AND
    passes full RDKit sanitization.

    Never returns True for purely alphabetic abbreviations or words such as
    'PC', 'PS', 'CS', 'SN', 'CN', 'BN', 'CO', 'NO', 'ION', or 'CON'.
    """
    if not text or re.search(r"\s", text):
        return False
    # Reject purely alphabetic strings (e.g., PC, PS, CS, SN, CN, BN, CO, NO)
    if re.fullmatch(r"[A-Za-z]+", text):
        return False
    # Require explicit SMILES structural characters or ring-closure syntax
    has_structural_syntax = bool(
        re.search(r"[=#()\[\].@/\\]", text)
        or re.search(r"[A-Za-z]\d", text)
    )
    if not has_structural_syntax:
        return False
    return is_valid_smiles(text)


class PubChemClient:
    """
    Client for querying the NCBI PubChem PUG REST API.
    Enables live chemical entity resolution and 2D similarity searches.
    Includes deterministic timeouts, <= 4 req/s rate limiting, 429/503 exponential
    backoff, read-only seed + atomic runtime disk caching, and offline fallback.
    """

    PUG_BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

    def __init__(
        self,
        timeout: float = 3.5,
        session: Optional[requests.Session] = None,
        min_request_interval: float = 0.25,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        cache_maxsize: int = 256,
    ):
        self.timeout = timeout
        self._owns_session = session is None
        self.session = session or requests.Session()
        self._headers = {
            "User-Agent": "Autonomous-ZIB-MAP/2.0 (Chemical-Discovery-Engine; contact: research@materials-map.org)",
            "Accept": "application/json",
        }
        self.min_request_interval = max(0.0, float(min_request_interval))
        self.max_retries = max(1, int(max_retries))
        self.backoff_base = max(0.0, float(backoff_base))
        self._cache_maxsize = max(16, int(cache_maxsize))
        self._smiles_to_name_cache: "OrderedDict[str, Optional[str]]" = OrderedDict()
        self._similarity_cache: "OrderedDict[Tuple[str, int, int], List[Dict[str, Any]]]" = OrderedDict()
        self._instance_lock = threading.RLock()

    def close(self) -> None:
        """Close the underlying HTTP session if owned by this client."""
        if self._owns_session and self.session is not None:
            try:
                self.session.close()
            except Exception:
                pass

    def __enter__(self) -> "PubChemClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _throttle(self) -> None:
        """Enforce <= 4 req/s across live requests to respect PubChem's 5 req/s ceiling."""
        global _LAST_REQUEST_MONOTONIC
        if self.min_request_interval <= 0.0:
            return
        with _RATE_LIMIT_LOCK:
            now = time.monotonic()
            elapsed = now - _LAST_REQUEST_MONOTONIC
            if _LAST_REQUEST_MONOTONIC > 0.0 and elapsed < self.min_request_interval:
                sleep_for = self.min_request_interval - elapsed
                time.sleep(sleep_for)
            _LAST_REQUEST_MONOTONIC = time.monotonic()

    def _request_with_retry(
        self,
        method: str,
        url: str,
        data: Optional[Dict[str, Any]] = None,
    ) -> Optional[requests.Response]:
        """Execute a throttled PubChem HTTP request with 429/503 exponential backoff."""
        for attempt in range(self.max_retries):
            self._throttle()
            if method == "POST":
                resp = self.session.post(
                    url, data=data, headers=self._headers, timeout=self.timeout
                )
            else:
                resp = self.session.get(
                    url, headers=self._headers, timeout=self.timeout
                )

            if resp.status_code in (429, 503):
                if attempt + 1 < self.max_retries:
                    retry_after_raw = (
                        resp.headers.get("Retry-After")
                        if hasattr(resp, "headers") and resp.headers
                        else None
                    )
                    delay = self.backoff_base * (2 ** attempt)
                    if retry_after_raw is not None:
                        try:
                            parsed_ra = float(retry_after_raw)
                            if math.isfinite(parsed_ra) and parsed_ra >= 0:
                                delay = min(max(delay, parsed_ra), 10.0)
                        except (TypeError, ValueError):
                            pass
                    logger.debug(
                        f"PubChem HTTP {resp.status_code} (attempt {attempt + 1}/{self.max_retries}); "
                        f"backing off {delay:.2f}s"
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                return resp

            return resp
        return None

    @staticmethod
    def _use_post_for_smiles(canon_smi: str) -> bool:
        """Use PubChem POST form body when SMILES contains path-breaking slashes or is long."""
        return ("/" in canon_smi) or ("\\" in canon_smi) or (len(canon_smi) > 200)

    def _lru_get(self, cache: OrderedDict, key: Any) -> Tuple[bool, Any]:
        with self._instance_lock:
            if key in cache:
                cache.move_to_end(key)
                return True, cache[key]
            return False, None

    def _lru_set(self, cache: OrderedDict, key: Any, value: Any) -> None:
        with self._instance_lock:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > self._cache_maxsize:
                cache.popitem(last=False)

    def name_to_smiles(self, chemical_name: str) -> Optional[str]:
        """
        Query PubChem to resolve a chemical name into a canonical isomeric SMILES string.
        Blocks nanomaterials/polymers/minerals, checks seed + runtime caches first,
        never auto-treats short alphabetic abbreviations as SMILES, and returns None
        if not found, invalid, or offline.
        """
        if not chemical_name or not isinstance(chemical_name, str) or not chemical_name.strip():
            return None

        clean_name = chemical_name.strip()

        # 1. Explicit nanomaterial / polymer / mineral blocklist -> smiles=None
        if is_non_small_molecule(clean_name):
            return None

        # 2. Check read-only seed + writable runtime disk cache
        cache = _get_pubchem_cache()
        cached_smi = cache.get(clean_name.lower())
        if cached_smi:
            return canonicalize_smiles(cached_smi)

        # 3. Only short-circuit as SMILES when explicit SMILES structural syntax is present
        if _looks_like_explicit_smiles(clean_name):
            return canonicalize_smiles(clean_name)

        # 4. Short-circuit confirmed recent 404 misses
        if _is_negative_cached(clean_name):
            return None

        encoded_name = requests.utils.quote(clean_name, safe="")
        url = (
            f"{self.PUG_BASE_URL}/compound/name/{encoded_name}"
            f"/property/IsomericSMILES,CanonicalSMILES,SMILES,MolecularWeight,IUPACName/JSON"
        )
        try:
            resp = self._request_with_retry("GET", url)
            if resp is None:
                return None
            if resp.status_code == 404:
                _record_negative_hit(clean_name)
                return None
            if resp.status_code == 200:
                data = resp.json()
                props = data.get("PropertyTable", {}).get("Properties", [])
                if props:
                    smi = (
                        props[0].get("IsomericSMILES")
                        or props[0].get("CanonicalSMILES")
                        or props[0].get("SMILES")
                    )
                    if smi:
                        can_smi = canonicalize_smiles(smi)
                        if can_smi:
                            _cache_pubchem_entry(clean_name, can_smi)
                            return can_smi
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            logger.debug(f"PubChem name_to_smiles query failed for '{clean_name}': {e}")

        return None

    def smiles_to_name(self, smiles: str) -> Optional[str]:
        """
        Query PubChem to resolve a SMILES string to its primary common chemical name or IUPAC synonym.
        Uses bounded in-memory LRU caching and POST for slash-containing / long SMILES.
        """
        canon_smi = canonicalize_smiles(smiles)
        if not canon_smi:
            return None

        hit, cached_val = self._lru_get(self._smiles_to_name_cache, canon_smi)
        if hit:
            return cached_val

        try:
            if self._use_post_for_smiles(canon_smi):
                url = f"{self.PUG_BASE_URL}/compound/smiles/synonyms/JSON"
                resp = self._request_with_retry("POST", url, data={"smiles": canon_smi})
            else:
                encoded_smi = requests.utils.quote(canon_smi, safe="")
                url = f"{self.PUG_BASE_URL}/compound/smiles/{encoded_smi}/synonyms/JSON"
                resp = self._request_with_retry("GET", url)

            if resp is not None and resp.status_code == 200:
                data = resp.json()
                info = data.get("InformationList", {}).get("Information", [])
                if info and "Synonym" in info[0] and info[0]["Synonym"]:
                    synonyms = info[0]["Synonym"]
                    chosen = synonyms[0]
                    for syn in synonyms:
                        if (
                            not re.match(r"^\d{2,7}-\d{2}-\d$", syn)
                            and not syn.startswith("NSC")
                            and not syn.startswith("CHEMBL")
                        ):
                            chosen = syn
                            break
                    self._lru_set(self._smiles_to_name_cache, canon_smi, chosen)
                    return chosen
            elif resp is not None and resp.status_code == 404:
                self._lru_set(self._smiles_to_name_cache, canon_smi, None)
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            logger.debug(f"PubChem smiles_to_name query failed for '{smiles}': {e}")

        return None

    def search_similar_compounds(
        self,
        query_smiles: str,
        threshold: int = 70,
        max_records: int = 8,
    ) -> List[Dict[str, Any]]:
        """
        Perform 2D fast similarity search on PubChem using Tanimoto threshold (percentage 0-100).
        Returns a list of candidate dictionaries with keys:
            name, smiles, cid, molecular_weight, iupac_name, source
        """
        canon_smi = canonicalize_smiles(query_smiles)
        if not canon_smi:
            return []

        cache_key = (canon_smi, int(threshold), int(max_records))
        hit, cached_list = self._lru_get(self._similarity_cache, cache_key)
        if hit:
            return [dict(item) for item in cached_list]

        candidates: List[Dict[str, Any]] = []
        try:
            if self._use_post_for_smiles(canon_smi):
                url = (
                    f"{self.PUG_BASE_URL}/compound/fastsimilarity_2d/smiles"
                    f"/property/Title,IsomericSMILES,CanonicalSMILES,SMILES,MolecularWeight,IUPACName/JSON"
                    f"?Threshold={int(threshold)}&MaxRecords={int(max_records)}"
                )
                resp = self._request_with_retry("POST", url, data={"smiles": canon_smi})
            else:
                encoded_smi = requests.utils.quote(canon_smi, safe="")
                url = (
                    f"{self.PUG_BASE_URL}/compound/fastsimilarity_2d/smiles/{encoded_smi}"
                    f"/property/Title,IsomericSMILES,CanonicalSMILES,SMILES,MolecularWeight,IUPACName/JSON"
                    f"?Threshold={int(threshold)}&MaxRecords={int(max_records)}"
                )
                resp = self._request_with_retry("GET", url)

            if resp is not None and resp.status_code == 200:
                data = resp.json()
                props = data.get("PropertyTable", {}).get("Properties", [])
                for item in props:
                    if not isinstance(item, dict):
                        continue
                    smi = (
                        item.get("IsomericSMILES")
                        or item.get("CanonicalSMILES")
                        or item.get("SMILES")
                    )
                    if not smi:
                        continue
                    c_smi = canonicalize_smiles(smi)
                    if not c_smi:
                        continue

                    cid_val = item.get("CID")
                    cand_name = (
                        item.get("Title")
                        or item.get("IUPACName")
                        or (f"PubChem CID {cid_val}" if cid_val else "PubChem Candidate")
                    )
                    raw_mw = item.get("MolecularWeight")
                    mw = 0.0
                    if raw_mw is not None:
                        try:
                            parsed_mw = float(raw_mw)
                            if math.isfinite(parsed_mw) and parsed_mw >= 0.0:
                                mw = parsed_mw
                        except (TypeError, ValueError):
                            mw = 0.0

                    candidates.append({
                        "name": cand_name,
                        "smiles": c_smi,
                        "cid": cid_val,
                        "molecular_weight": mw,
                        "iupac_name": item.get("IUPACName"),
                        "source": "PubChem Dynamic Discovery (ChemCrow API)",
                    })
                self._lru_set(self._similarity_cache, cache_key, [dict(c) for c in candidates])
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            logger.debug(f"PubChem fast similarity search failed for '{query_smiles}': {e}")

        return candidates
