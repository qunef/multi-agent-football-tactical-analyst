import os
import json
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

STATSAPI_KEY = os.getenv("THESTATSAPI_KEY", "")
BASE_URL = "https://api.thestatsapi.com/api/football"
HEADERS = {
    "Authorization": f"Bearer {STATSAPI_KEY}",
    "Content-Type": "application/json",
}

CACHE_DIR = "statsapi_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def cached_get(endpoint: str, params: dict = None) -> dict:
    """Mengambil data dari cache lokal jika tersedia, atau memanggil TheStatsAPI lalu menyimpannya."""
    param_str = "_".join(f"{k}-{v}" for k, v in sorted((params or {}).items()))
    safe_name = f"{endpoint.strip('/').replace('/', '_')}_{param_str}.json"
    cache_path = os.path.join(CACHE_DIR, safe_name)

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached_data = json.load(f)
        return {"_source": "LOCAL_CACHE", "data": cached_data}

    if not STATSAPI_KEY:
        return {"_source": "ERROR", "message": "THESTATSAPI_KEY belum diatur di file .env"}

    url = f"{BASE_URL}/{endpoint.lstrip('/')}"
    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        return {"_source": "LIVE_API", "data": data}
    except requests.exceptions.HTTPError as e:
        return {"_source": "HTTP_ERROR", "status_code": resp.status_code, "detail": str(e)}
    except Exception as e:
        return {"_source": "REQUEST_ERROR", "detail": str(e)}


def _safe_dump(payload: dict, max_chars: int = 16000) -> str:
    """Membatasi ukuran teks JSON agar tidak melebihi batas token per menit (TPM) LLM."""
    text = json.dumps(payload, ensure_ascii=False)
    if len(text) > max_chars:
        return text[:max_chars] + "... [TRUNCATED_FOR_CONTEXT_LIMIT]"
    return text


@tool
def search_competitions(query: str) -> str:
    """Mencari competition_id dan current_season_id berdasarkan nama kompetisi (contoh: 'World Cup', 'Premier League')."""
    res = cached_get("competitions", params={"search": query})
    return _safe_dump(res)


@tool
def get_competition_seasons(competition_id: str) -> str:
    """Mengambil daftar musim (season_id) yang tersedia untuk sebuah competition_id."""
    res = cached_get(f"competitions/{competition_id}/seasons")
    return _safe_dump(res)


@tool
def list_matches(competition_id: str, season_id: str) -> str:
    """Mengambil daftar pertandingan beserta match_id, tim bertanding, skor, dan status berdasarkan competition_id dan season_id."""
    res = cached_get("matches", params={"competition_id": competition_id, "season_id": season_id})
    return _safe_dump(res)


@tool
def get_match_stats(match_id: str) -> str:
    """Mengambil statistik agregat 1 pertandingan penuh (xG, possession, total shots, passes, corners) berdasarkan match_id."""
    res = cached_get(f"matches/{match_id}/stats")
    return _safe_dump(res)


@tool
def get_match_timeline(match_id: str) -> str:
    """Mengambil kronologi lengkap gol, kartu kuning/merah, dan pergantian pemain dari menit 1 sampai akhir laga."""
    res = cached_get(f"matches/{match_id}/timeline")
    return _safe_dump(res)


@tool
def get_match_player_stats(match_id: str) -> str:
    """Mengambil statistik performa individu setiap pemain yang bermain dalam pertandingan tersebut."""
    res = cached_get(f"matches/{match_id}/player-stats")
    return _safe_dump(res)


ALL_TOOLS = [
    search_competitions,
    get_competition_seasons,
    list_matches,
    get_match_stats,
    get_match_timeline,
    get_match_player_stats,
]