"""
Agente Híbrido de IA para Mecánica de Rocas (Versión Cloud Ligera)
==================================================================
Optimizado para Streamlit Community Cloud (~1 GB RAM) usando:
- API gratuita de Gemini (`google-genai`, `gemini-3.5-flash-lite`) únicamente para chat,
  enrutamiento híbrido, traducción/expansión técnica y redacción final.
- Índice local ligero BM25 + TF-IDF (`scikit-learn` / `scipy` / `numpy`) sobre
  `./rocas_db_cloud/` sin llamadas a APIs de embeddings ni dependencias pesadas.

Ejecutar localmente para probar:
    python -m streamlit run app_cloud.py

Requisitos previos para despliegue:
1. Ejecutar UNA vez en local `python construir_db_cloud.py` para generar `./rocas_db_cloud/`.
2. Subir al repositorio: `app_cloud.py`, `requirements_cloud.txt`, `base_datos_minas.csv`
   y la carpeta `./rocas_db_cloud/`.
3. Configurar `GEMINI_API_KEY` en Streamlit Cloud -> Settings -> Secrets.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("agente_mecanica_rocas_cloud")

# =============================================================================
# 1. CONFIGURACIÓN GLOBAL Y CONSTANTES
# =============================================================================

CLOUD_DB_DIR = Path("./rocas_db_cloud")
METADATA_FILE = CLOUD_DB_DIR / "metadata.json"
TFIDF_MATRIX_FILE = CLOUD_DB_DIR / "tfidf_matrix.npz"
TFIDF_VOCAB_FILE = CLOUD_DB_DIR / "tfidf_vocab.json"
BM25_MATRIX_FILE = CLOUD_DB_DIR / "bm25_matrix.npz"
BM25_VOCAB_FILE = CLOUD_DB_DIR / "bm25_vocab.json"
CSV_PATH = Path("./base_datos_minas.csv")

LLM_MODEL = "gemini-3.5-flash-lite"
TOKEN_PATTERN = r"(?u)\b[a-z0-9]{2,}\b"
BM25_WEIGHT = 0.55
TFIDF_WEIGHT = 0.45
EXACT_PHRASE_BOOST = 0.45
SECONDARY_BIGRAM_BOOST = 0.12

MAX_RAG_CANDIDATES = 30
MAX_RAG_PAGES = 3
MAX_RAG_CHARS = 12000
MAX_RAG_SUMMARY_CHARS = 16000
API_RETRY_DELAYS_S: Tuple[int, ...] = (2, 4, 8)
MENSAJE_SERVIDOR_OCUPADO = (
    "⚠️ El servidor de Gemini está temporalmente ocupado en este momento. "
    "Por favor, intenta enviar tu consulta nuevamente en unos segundos."
)
MENSAJE_ERROR_GENERICO = (
    "⚠️ No se pudo generar la respuesta en este momento debido a un problema temporal de conexión "
    "con el servicio. Por favor, intenta nuevamente en unos segundos."
)

CSV_COLUMNS = [
    "Paper",
    "Nombre_Mina",
    "Ubicacion",
    "Prof_Min_m",
    "Prof_Max_m",
    "UCS_Min_MPa",
    "UCS_Max_MPa",
    "Pagina",
    "Evidencia",
    "Contexto",
]

MINE_GENERIC_WORDS = {
    "mine",
    "mina",
    "mines",
    "minas",
    "project",
    "proyecto",
    "deposit",
    "yacimiento",
    "operation",
    "operacion",
    "underground",
    "subterranea",
    "open",
    "pit",
    "block",
    "cave",
    "caving",
    "complex",
    "complejo",
    "division",
    "district",
    "distrito",
    "gold",
    "copper",
    "nickel",
    "zinc",
    "iron",
    "silver",
    "platinum",
    "diamond",
    "coal",
    "potash",
    "the",
    "la",
    "el",
    "los",
    "las",
    "de",
    "del",
    "of",
}

MINE_ALIAS_MAP: Dict[str, str] = {
    "kiirunavaara": "kiruna",
    "kiirunavaara kiruna": "kiruna",
    "kiruna kiirunavaara": "kiruna",
    "kiruna": "kiruna",
    "kidd creek": "kidd",
    "kidd": "kidd",
    "rwd": "ridgeway",
    "rwd bc": "ridgeway",
    "ridgeway deeps": "ridgeway",
    "ridgeway sublevel": "ridgeway",
    "ridgeway": "ridgeway",
    "ce pc1": "cadia east",
    "ce pc2": "cadia east",
    "cadia east pc1": "cadia east",
    "cadia east pc2": "cadia east",
    "cadia east": "cadia east",
    "dmlz": "deep mill level zone",
    "deep mill level zone": "deep mill level zone",
    "doz": "deep ore zone",
    "deep ore zone": "deep ore zone",
    "gwalia deeps": "gwalia deeps",
    "sons of gwalia": "gwalia deeps",
    "gwalia": "gwalia deeps",
    "el teniente": "el teniente",
    "teniente": "el teniente",
    "mt isa": "mount isa",
    "mt lsa": "mount isa",
    "mount isa": "mount isa",
    "mt charlotte": "mount charlotte",
    "mount charlotte": "mount charlotte",
}

PLACEHOLDER_UBICACIONES = {
    "none",
    "null",
    "nan",
    "nr",
    "n/a",
    "na",
    "unknown",
    "desconocida",
    "desconocido",
    "sin especificar",
    "no especificada",
    "no especificado",
    "ubicacion no especificada",
    "not specified",
    "unspecified",
}

RE_CONFERENCIA_LINEA = re.compile(
    r"(?im)^[^\n]*(?:"
    r"(?:deep\s+mining|caving|ground\s+support|mining\s+geomechanical\s+risk|"
    r"underground\s+mining\s+technology|massmin|rasim)\s+\d{4}[^\n]*|"
    r"australian\s+centre\s+for\s+geomechanics[^\n]*|"
    r"southern\s+african\s+institute\s+of\s+mining[^\n]*|"
    r"©\s*\d{4}\s+[^\n]*isbn[^\n]*|"
    r"isbn\s*97[89][-\d\s]+[^\n]*"
    r")$"
)

# =============================================================================
# 2. CLIENTE Y ENVOLTORIOS PARA GEMINI (`google-genai`)
# =============================================================================


def obtener_gemini_api_key() -> str:
    """Lee GEMINI_API_KEY desde st.secrets (Streamlit Cloud) con fallback a os.environ."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if val:
                return val
        if "GOOGLE_API_KEY" in st.secrets:
            val = str(st.secrets["GOOGLE_API_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


@st.cache_resource(show_spinner=False)
def obtener_cliente_gemini(api_key: str) -> genai.Client:
    """Instancia y cachea el cliente oficial google-genai."""
    return genai.Client(api_key=api_key)


def _es_error_reintentable_gemini(exc: Exception) -> bool:
    """Detecta errores 503 UNAVAILABLE, sobrecarga temporal o límites transitorios de Gemini."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "503",
            "unavailable",
            "overloaded",
            "overload",
            "high demand",
            "try again later",
            "temporarily",
            "service unavailable",
            "429",
            "resource_exhausted",
            "quota",
            "rate",
            "too many requests",
            "500",
            "502",
            "504",
            "internal",
            "deadline",
            "timeout",
        )
    )


def _llamar_gemini_con_reintentos(
    fn: Any,
    *,
    etiqueta: str = "gemini",
    sleep_fn: Any = time.sleep,
) -> Any:
    """
    Ejecuta una llamada síncrona a Gemini con hasta 3 reintentos progresivos (2s, 4s, 8s)
    ante errores 503 UNAVAILABLE o sobrecarga temporal del servidor.
    """
    total_reintentos = len(API_RETRY_DELAYS_S)
    for intento in range(total_reintentos + 1):
        try:
            return fn()
        except Exception as exc:
            if not _es_error_reintentable_gemini(exc) or intento >= total_reintentos:
                raise
            espera = API_RETRY_DELAYS_S[intento]
            logger.warning(
                "[%s] Error temporal de servidor (%s). Reintento %d/%d en %ds...",
                etiqueta,
                type(exc).__name__,
                intento + 1,
                total_reintentos,
                espera,
            )
            sleep_fn(espera)
    return None


def gemini_generate_text(
    client: genai.Client,
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
) -> str:
    """Llamada síncrona a Gemini con hasta 3 reintentos progresivos (2s, 4s, 8s)."""
    resp = _llamar_gemini_con_reintentos(
        lambda: client.models.generate_content(
            model=LLM_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        ),
        etiqueta="gemini_generate_text",
    )
    return (getattr(resp, "text", None) or "").strip()


def _construir_herramientas_gemini() -> types.Tool:
    """Declara las dos herramientas del agente híbrido en formato oficial google-genai."""
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="consultar_tabla_minas",
                description=(
                    "Consulta determinista sobre la base de datos tabular de minas (base_datos_minas.csv). "
                    "Úsala para conteos totales, cuántas minas tienen profundidad o UCS registrado, "
                    "filtros numéricos (> 1000 m, entre X y Y), rankings (más profunda, menor UCS), "
                    "estadísticas o consultar profundidad/UCS/ubicación de una mina específica."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "nombre_mina": {"type": "string", "description": "Nombre específico de la mina."},
                        "ubicacion": {"type": "string", "description": "País o región de la mina."},
                        "prof_min_filtro": {"type": "number", "description": "Profundidad mínima en metros."},
                        "prof_max_filtro": {"type": "number", "description": "Profundidad máxima en metros."},
                        "ucs_min_filtro": {"type": "number", "description": "UCS mínimo en MPa."},
                        "ucs_max_filtro": {"type": "number", "description": "UCS máximo en MPa."},
                        "solo_con_profundidad": {
                            "type": "boolean",
                            "description": "True si se piden solo minas con profundidad registrada.",
                        },
                        "solo_con_ucs": {
                            "type": "boolean",
                            "description": "True si se piden solo minas con UCS registrado.",
                        },
                        "ordenar_por": {
                            "type": "string",
                            "enum": ["prof_desc", "prof_asc", "ucs_desc", "ucs_asc"],
                            "description": "Criterio de ranking.",
                        },
                        "top_n": {"type": "integer", "description": "Número máximo de resultados."},
                    },
                },
            ),
            types.FunctionDeclaration(
                name="buscar_teoria_rag",
                description=(
                    "Búsqueda documental científica con Parent-Page Retrieval en los papers de mecánica de rocas. "
                    "Úsala para conceptos teóricos, ecuaciones, criterios geomecánicos (Mathews, Lunder & Pakalnis, "
                    "Hoek-Brown, block caving, peligro sísmico, estallidos de roca, altos esfuerzos, fortificación, "
                    "metodologías, resúmenes de papers o discusión técnica de un caso de estudio)."
                ),
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "consulta": {
                            "type": "string",
                            "description": "Consulta técnica detallada a buscar en los papers.",
                        }
                    },
                    "required": ["consulta"],
                },
            ),
        ]
    )


def extraer_function_calls_gemini(resp: Any) -> List[Dict[str, Any]]:
    """Extrae function_calls de una respuesta google-genai normalizándolos a diccionarios."""
    raw_calls = getattr(resp, "function_calls", None)
    if not raw_calls:
        return []
    parsed: List[Dict[str, Any]] = []
    for call in raw_calls:
        name = str(getattr(call, "name", "") or "")
        args_raw = getattr(call, "args", None)
        args = dict(args_raw) if isinstance(args_raw, dict) else {}
        if name:
            parsed.append({"name": name, "arguments": args})
    return parsed


# =============================================================================
# 3. UTILIDADES DE TEXTO Y NORMALIZACIÓN (IDÉNTICAS A app_web.py)
# =============================================================================


def normalizar_texto(texto: str) -> str:
    """Elimina tildes, pasa a minúsculas y colapsa espacios."""
    texto_nfkd = unicodedata.normalize("NFKD", texto or "")
    sin_tildes = "".join(ch for ch in texto_nfkd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", sin_tildes.lower()).strip()


def normalizar_nombre_mina(nombre: str) -> str:
    """Normaliza el nombre de una mina y aplica consolidación de alias conocidos."""
    limpio = re.sub(r"[^a-z0-9\s]", " ", normalizar_texto(nombre))
    tokens = [t for t in limpio.split() if t and t not in MINE_GENERIC_WORDS]
    if not tokens:
        tokens = [t for t in limpio.split() if t]
    clave = " ".join(tokens)
    return MINE_ALIAS_MAP.get(clave, clave)


def convertir_profundidad_a_metros(valor: float, unidad: str) -> float:
    """Convierte km (*1000) y ft (*0.3048) a metros."""
    u = (unidad or "").lower().strip().rstrip(".")
    if u in {"km", "kilometer", "kilometers", "kilometre", "kilometres"}:
        return valor * 1000.0
    if u in {"ft", "feet", "foot"}:
        return valor * 0.3048
    return valor


def preprocesar_para_busqueda(texto: str) -> str:
    """Normaliza tildes, símbolos geomecánicos (σ -> sigma), etiquetas HTML y puntuación."""
    t = re.sub(r"<br\s*/?>", " ", texto or "", flags=re.IGNORECASE)
    t = re.sub(r"</?(?:sup|sub|mark)>", "", t, flags=re.IGNORECASE)
    t = t.replace("σ", " sigma ").replace("𝜎", " sigma ").replace("κ", " kappa ")
    t_nfkd = unicodedata.normalize("NFKD", t)
    sin_tildes = "".join(ch for ch in t_nfkd if not unicodedata.combining(ch))
    limpio = re.sub(r"[^a-z0-9\s]", " ", sin_tildes.lower())
    return re.sub(r"\s+", " ", limpio).strip()


# =============================================================================
# 4. ÍNDICE HÍBRIDO LOCAL LIGERO BM25 + TF-IDF (./rocas_db_cloud/)
# =============================================================================


class CloudHybridIndex:
    """
    Índice léxico-estadístico ligero basado en Okapi BM25 + similitud coseno TF-IDF
    (matrices dispersas CSR de scipy + CountVectorizer de scikit-learn + NumPy).
    Sin dependencias de APIs de embeddings, ChromaDB, SQLite, PyTorch ni Sentence-Transformers.
    """

    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        papers: List[str],
        titulos_p1: Dict[str, str],
        tfidf_matrix: Optional[sparse.csr_matrix] = None,
        tfidf_vocab: Optional[Dict[str, int]] = None,
        tfidf_idf: Optional[np.ndarray] = None,
        tfidf_ngram_range: Tuple[int, int] = (1, 2),
        bm25_matrix: Optional[sparse.csr_matrix] = None,
        bm25_vocab: Optional[Dict[str, int]] = None,
        bm25_ngram_range: Tuple[int, int] = (1, 2),
    ) -> None:
        self.chunks = chunks
        self.papers = sorted(set(papers))
        self.titulos_p1 = titulos_p1

        self.tfidf_matrix = tfidf_matrix
        self.tfidf_idf = tfidf_idf
        self.tfidf_cv = (
            CountVectorizer(
                vocabulary=tfidf_vocab,
                ngram_range=tfidf_ngram_range,
                token_pattern=TOKEN_PATTERN,
                dtype=np.float32,
            )
            if tfidf_vocab
            else None
        )

        self.bm25_matrix = bm25_matrix
        self.bm25_cv = (
            CountVectorizer(
                vocabulary=bm25_vocab,
                ngram_range=bm25_ngram_range,
                binary=True,
                token_pattern=TOKEN_PATTERN,
                dtype=np.float32,
            )
            if bm25_vocab
            else None
        )

        self.tfidf_terms = len(tfidf_vocab) if tfidf_vocab else 0
        self.bm25_terms = len(bm25_vocab) if bm25_vocab else 0
        self._norm_texts: List[str] = [
            " "
            + preprocesar_para_busqueda(
                f"{c.get('seccion', '')} {c.get('text', '')}"
                if c.get("seccion") and c.get("seccion") != "General"
                else str(c.get("text", ""))
            )
            + " "
            for c in self.chunks
        ]

        self.by_paper: Dict[str, List[int]] = {}
        self.by_paper_page: Dict[Tuple[str, int], List[int]] = {}

        for idx, ch in enumerate(self.chunks):
            p = str(ch.get("paper", ""))
            pag = int(ch.get("pagina", 0))
            self.by_paper.setdefault(p, []).append(idx)
            self.by_paper_page.setdefault((p, pag), []).append(idx)

        for _key, idxs in self.by_paper_page.items():
            idxs.sort(key=lambda i: int(self.chunks[i].get("chunk_idx", 0)))

    @classmethod
    def from_disk(cls, db_dir: Path = CLOUD_DB_DIR) -> "CloudHybridIndex":
        meta_path = db_dir / "metadata.json"
        tfidf_mat_path = db_dir / "tfidf_matrix.npz"
        tfidf_voc_path = db_dir / "tfidf_vocab.json"
        bm25_mat_path = db_dir / "bm25_matrix.npz"
        bm25_voc_path = db_dir / "bm25_vocab.json"

        requeridos = (meta_path, tfidf_mat_path, tfidf_voc_path, bm25_mat_path, bm25_voc_path)
        if not all(p.exists() for p in requeridos):
            return cls(chunks=[], papers=[], titulos_p1={})

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tfidf_vdata = json.loads(tfidf_voc_path.read_text(encoding="utf-8"))
        bm25_vdata = json.loads(bm25_voc_path.read_text(encoding="utf-8"))

        X_tfidf = sparse.load_npz(tfidf_mat_path).tocsr().astype(np.float32)
        X_bm25 = sparse.load_npz(bm25_mat_path).tocsr().astype(np.float32)

        chunks = meta.get("chunks") or []
        n = min(len(chunks), X_tfidf.shape[0], X_bm25.shape[0])
        if n < len(chunks):
            chunks = chunks[:n]
            X_tfidf = X_tfidf[:n]
            X_bm25 = X_bm25[:n]

        papers = meta.get("papers") or sorted(
            {str(c.get("paper", "")) for c in chunks if c.get("paper")}
        )
        titulos_p1 = meta.get("titulos_p1") or {}
        ng = tuple(tfidf_vdata.get("ngram_range") or (1, 2))
        bm25_ng = tuple(bm25_vdata.get("ngram_range") or (1, 1))

        return cls(
            chunks=chunks,
            papers=papers,
            titulos_p1=titulos_p1,
            tfidf_matrix=X_tfidf,
            tfidf_vocab={str(k): int(v) for k, v in (tfidf_vdata.get("vocabulary") or {}).items()},
            tfidf_idf=np.asarray(tfidf_vdata.get("idf") or [], dtype=np.float32),
            tfidf_ngram_range=(int(ng[0]), int(ng[1])),
            bm25_matrix=X_bm25,
            bm25_vocab={str(k): int(v) for k, v in (bm25_vdata.get("vocabulary") or {}).items()},
            bm25_ngram_range=(int(bm25_ng[0]), int(bm25_ng[1])),
        )

    def count(self) -> int:
        return len(self.chunks)

    def query(
        self,
        query_text: str,
        *,
        n_results: int = MAX_RAG_CANDIDATES,
        paper_filter: Optional[str] = None,
        exact_phrases: Optional[Iterable[str]] = None,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        """
        Combina Okapi BM25 + similitud coseno TF-IDF (unigramas y bigramas) + refuerzo de
        frases técnicas exactas sobre todos los chunks o restringido a `paper_filter`.
        """
        if self.count() == 0 or self.tfidf_matrix is None or self.bm25_matrix is None:
            return []

        q_proc = preprocesar_para_busqueda(query_text)
        if not q_proc:
            return []

        if paper_filter:
            idxs = self.by_paper.get(paper_filter) or []
            if not idxs:
                return []
            X_tfidf_sub = self.tfidf_matrix[idxs]
            X_bm25_sub = self.bm25_matrix[idxs]
        else:
            idxs = None
            X_tfidf_sub = self.tfidf_matrix
            X_bm25_sub = self.bm25_matrix

        n_sub = X_tfidf_sub.shape[0]
        bm25_scores = np.zeros(n_sub, dtype=np.float32)
        tfidf_scores = np.zeros(n_sub, dtype=np.float32)

        # 1) Okapi BM25 exacto (unigramas + bigramas) mediante multiplicación dispersa CSR
        if self.bm25_cv is not None:
            q_bm25 = self.bm25_cv.transform([q_proc]).astype(np.float32)
            if q_bm25.nnz > 0:
                bm25_scores = np.asarray(X_bm25_sub.dot(q_bm25.T).toarray(), dtype=np.float32).ravel()

        # 2) Similitud coseno TF-IDF (unigramas + bigramas, sublinear TF + IDF guardado + norma L2)
        if self.tfidf_cv is not None and self.tfidf_idf is not None and self.tfidf_idf.size > 0:
            q_cnt = self.tfidf_cv.transform([q_proc]).tocsr().astype(np.float32)
            if q_cnt.nnz > 0:
                q_cnt.data = 1.0 + np.log(q_cnt.data)
                q_tfidf = q_cnt.multiply(self.tfidf_idf).tocsr()
                q_norm = float(np.sqrt(q_tfidf.multiply(q_tfidf).sum()))
                if q_norm > 1e-12:
                    q_tfidf = q_tfidf / q_norm
                    tfidf_scores = np.asarray(
                        X_tfidf_sub.dot(q_tfidf.T).toarray(), dtype=np.float32
                    ).ravel()

        max_bm25 = float(bm25_scores.max()) if bm25_scores.size else 0.0
        max_tfidf = float(tfidf_scores.max()) if tfidf_scores.size else 0.0

        bm25_norm = (bm25_scores / max_bm25) if max_bm25 > 0.0 else bm25_scores
        tfidf_norm = (tfidf_scores / max_tfidf) if max_tfidf > 0.0 else tfidf_scores
        combined = (BM25_WEIGHT * bm25_norm) + (TFIDF_WEIGHT * tfidf_norm)

        # 3) Boost por coincidencia literal de frases técnicas exactas y bigramas clave
        primary_phrases: List[str] = []
        vistos_p: set[str] = set()
        for ph in exact_phrases or ():
            p_norm = preprocesar_para_busqueda(ph)
            if len(p_norm.split()) >= 2 and p_norm not in vistos_p:
                vistos_p.add(p_norm)
                primary_phrases.append(p_norm)

        # Bigramas técnicos consecutivos del inicio de la consulta (si existen en vocabulario TF-IDF)
        secondary_bigrams: List[str] = []
        if self.tfidf_cv is not None and isinstance(self.tfidf_cv.vocabulary, dict):
            vocab_tfidf = self.tfidf_cv.vocabulary
            q_toks = [t for t in q_proc.split() if len(t) >= 2]
            for a, b in zip(q_toks[:10], q_toks[1:11]):
                bg = f"{a} {b}"
                if bg in vocab_tfidf and bg not in vistos_p and bg not in secondary_bigrams:
                    secondary_bigrams.append(bg)
                    if len(secondary_bigrams) >= 5:
                        break

        if primary_phrases or secondary_bigrams:
            phrase_boost = np.zeros(n_sub, dtype=np.float32)
            for local_i in range(n_sub):
                doc_idx = idxs[local_i] if idxs is not None else local_i
                doc_txt = self._norm_texts[doc_idx]
                boost_val = 0.0
                for ph in primary_phrases:
                    needle = f" {ph} "
                    if needle in doc_txt:
                        occ = doc_txt.count(needle)
                        boost_val += EXACT_PHRASE_BOOST * (1.0 + 0.20 * min(occ - 1, 2))
                sec_val = 0.0
                for bg in secondary_bigrams:
                    if f" {bg} " in doc_txt:
                        sec_val += SECONDARY_BIGRAM_BOOST
                boost_val += min(sec_val, SECONDARY_BIGRAM_BOOST * 2.0)
                if boost_val > 0.0:
                    phrase_boost[local_i] = boost_val
            combined = combined + phrase_boost

        if float(combined.max()) <= 0.0:
            return []

        positivos = np.flatnonzero(combined > 0.0)
        if positivos.size == 0:
            return []

        k = min(n_results, positivos.size)
        sub_scores = combined[positivos]
        if k < positivos.size:
            top_rel = np.argpartition(sub_scores, -k)[-k:]
            top_rel = top_rel[np.argsort(sub_scores[top_rel])[::-1]]
        else:
            top_rel = np.argsort(sub_scores)[::-1]

        top_local = positivos[top_rel]
        if idxs is not None:
            return [(float(combined[int(i)]), self.chunks[idxs[int(i)]]) for i in top_local]
        return [(float(combined[int(i)]), self.chunks[int(i)]) for i in top_local]

    def get_page_chunks(self, paper: str, pagina: int) -> List[Dict[str, Any]]:
        idxs = self.by_paper_page.get((paper, int(pagina))) or []
        return [self.chunks[i] for i in idxs]

    def get_all_pages_for_paper(self, paper: str) -> List[Tuple[int, str, str]]:
        """Reconstruye en orden todas las páginas indexadas de un PDF específico."""
        idxs = self.by_paper.get(paper) or []
        if not idxs:
            return []
        por_pagina: Dict[int, List[Dict[str, Any]]] = {}
        for i in idxs:
            ch = self.chunks[i]
            por_pagina.setdefault(int(ch.get("pagina", 0)), []).append(ch)

        paginas: List[Tuple[int, str, str]] = []
        for pnum in sorted(por_pagina):
            ordenados = sorted(por_pagina[pnum], key=lambda c: int(c.get("chunk_idx", 0)))
            texto_pag = unir_chunks_sin_solape([str(c.get("text") or "") for c in ordenados])
            secciones = [
                str(c.get("seccion", ""))
                for c in ordenados
                if c.get("seccion") and str(c.get("seccion")) != "General"
            ]
            sec_label = secciones[0] if secciones else "General"
            if texto_pag:
                paginas.append((pnum, sec_label, texto_pag))
        return paginas

    def obtener_titulos_p1(self) -> Dict[str, str]:
        """Devuelve encabezados limpios de p.1 precalculados o reconstruidos al vuelo."""
        if self.titulos_p1:
            return self.titulos_p1
        encabezados: Dict[str, str] = {}
        for paper in self.papers:
            p1_chunks = self.get_page_chunks(paper, 1)
            bruto = "\n".join(str(c.get("text") or "") for c in p1_chunks[:2])
            lineas = [
                ln for ln in bruto.splitlines() if not (ln.strip() and RE_CONFERENCIA_LINEA.match(ln.strip()))
            ]
            limpio = "\n".join(lineas).strip()
            corte_abs = re.search(
                r"(?im)^\s*(?:#{1,6}\s*)?(?:\*{1,2})?\s*(?:abstract|synopsis|1\s+introduction|introduction)\b",
                limpio,
            )
            if corte_abs and corte_abs.start() >= 40:
                encabezados[paper] = limpio[: corte_abs.start()].strip()
            else:
                encabezados[paper] = limpio[:550].strip()
        return encabezados


# =============================================================================
# 5. HERRAMIENTA TABULAR DETERMINISTA (PANDAS + PARSER HÍBRIDO REGEX)
# =============================================================================


def cargar_csv_minas(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """Carga base_datos_minas.csv con tipos numéricos consistentes."""
    if not csv_path.exists():
        return pd.DataFrame(columns=CSV_COLUMNS)
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return pd.DataFrame(columns=CSV_COLUMNS)

    for col in CSV_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[CSV_COLUMNS].copy()
    for col_num in ("Prof_Min_m", "Prof_Max_m", "UCS_Min_MPa", "UCS_Max_MPa"):
        df[col_num] = pd.to_numeric(df[col_num], errors="coerce")
    df["Pagina"] = df["Pagina"].fillna("").astype(str)
    return df


def completar_args_tabla(
    pregunta: str,
    args: Optional[Dict[str, Any]] = None,
    minas_conocidas: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Parser determinista en regex que complementa o corrige los argumentos del
    Function Calling de Gemini para garantizar que filtros numéricos, rankings,
    presencia de datos y nombres de minas lleguen exactamente a Pandas.
    """
    res: Dict[str, Any] = dict(args or {})
    q = normalizar_texto(pregunta)

    # 1. Filtros de rango para profundidad (m o km)
    m_prof_entre = re.search(
        r"(?:profundidad|profund[oa]s?|debajo|nivel)[^\n]{0,35}?\bentre\s+"
        r"(\d+(?:[.,]\d+)?)\s*(km|m)?\s*(?:y|a|-)\s*(\d+(?:[.,]\d+)?)\s*(km|m)?\b",
        q,
    )
    if m_prof_entre:
        v1 = float(m_prof_entre.group(1).replace(",", "."))
        u1 = m_prof_entre.group(2) or m_prof_entre.group(4) or "m"
        v2 = float(m_prof_entre.group(3).replace(",", "."))
        u2 = m_prof_entre.group(4) or m_prof_entre.group(2) or "m"
        res["prof_min_filtro"] = convertir_profundidad_a_metros(v1, u1)
        res["prof_max_filtro"] = convertir_profundidad_a_metros(v2, u2)
        res["solo_con_profundidad"] = True

    # 2. Umbral mínimo de profundidad (> X m, mayor a X m, más de X m)
    if res.get("prof_min_filtro") is None:
        m_prof_gt = re.search(
            r"(?:profundidad|profund[oa]s?)[^\n]{0,30}?"
            r"(?:>|>=|mayor(?:es)?\s+(?:a|que|o\s+igual\s+a)|mas\s+de|superior(?:es)?\s+a|sobre|por\s+encima\s+de)\s*"
            r"(\d+(?:[.,]\d+)?)\s*(km|m)?\b",
            q,
        ) or re.search(
            r"(?:>|>=|mayor(?:es)?\s+(?:a|que)|mas\s+de|sobre|superan?\s+(?:los\s+)?)\s*(\d+(?:[.,]\d+)?)\s*(km|m)\b"
            r"(?:\s+de\s+profundidad)?",
            q,
        )
        if m_prof_gt:
            v = float(m_prof_gt.group(1).replace(",", "."))
            u = m_prof_gt.group(2) or "m"
            res["prof_min_filtro"] = convertir_profundidad_a_metros(v, u)
            res["solo_con_profundidad"] = True

    # 3. Umbral máximo de profundidad (< X m, menor a X m, menos de X m)
    if res.get("prof_max_filtro") is None:
        m_prof_lt = re.search(
            r"(?:profundidad|profund[oa]s?)[^\n]{0,30}?"
            r"(?:<|<=|menor(?:es)?\s+(?:a|que|o\s+igual\s+a)|menos\s+de|inferior(?:es)?\s+a|bajo|debajo\s+de)\s*"
            r"(\d+(?:[.,]\d+)?)\s*(km|m)?\b",
            q,
        )
        if m_prof_lt:
            v = float(m_prof_lt.group(1).replace(",", "."))
            u = m_prof_lt.group(2) or "m"
            res["prof_max_filtro"] = convertir_profundidad_a_metros(v, u)
            res["solo_con_profundidad"] = True

    # 4. Filtros de rango y umbrales para UCS (MPa)
    m_ucs_entre = re.search(
        r"(?:ucs|resistencia)[^\n]{0,35}?\bentre\s+"
        r"(\d+(?:[.,]\d+)?)\s*(?:mpa)?\s*(?:y|a|-)\s*(\d+(?:[.,]\d+)?)\s*(?:mpa)?\b",
        q,
    )
    if m_ucs_entre:
        res["ucs_min_filtro"] = float(m_ucs_entre.group(1).replace(",", "."))
        res["ucs_max_filtro"] = float(m_ucs_entre.group(2).replace(",", "."))
        res["solo_con_ucs"] = True

    if res.get("ucs_min_filtro") is None:
        m_ucs_gt = re.search(
            r"(?:ucs|resistencia)[^\n]{0,30}?"
            r"(?:>|>=|mayor(?:es)?\s+(?:a|que)|mas\s+de|superior(?:es)?\s+a|sobre)\s*"
            r"(\d+(?:[.,]\d+)?)\s*(?:mpa)?\b",
            q,
        ) or re.search(
            r"(?:>|>=|mayor(?:es)?\s+(?:a|que)|mas\s+de|sobre)\s*(\d+(?:[.,]\d+)?)\s*mpa\b",
            q,
        )
        if m_ucs_gt:
            res["ucs_min_filtro"] = float(m_ucs_gt.group(1).replace(",", "."))
            res["solo_con_ucs"] = True

    if res.get("ucs_max_filtro") is None:
        m_ucs_lt = re.search(
            r"(?:ucs|resistencia)[^\n]{0,30}?"
            r"(?:<|<=|menor(?:es)?\s+(?:a|que)|menos\s+de|inferior(?:es)?\s+a|bajo)\s*"
            r"(\d+(?:[.,]\d+)?)\s*(?:mpa)?\b",
            q,
        ) or re.search(
            r"(?:<|<=|menor(?:es)?\s+(?:a|que)|menos\s+de|bajo)\s*(\d+(?:[.,]\d+)?)\s*mpa\b",
            q,
        )
        if m_ucs_lt:
            res["ucs_max_filtro"] = float(m_ucs_lt.group(1).replace(",", "."))
            res["solo_con_ucs"] = True

    # 5. Rankings (más profunda, menos profunda, mayor/menor UCS)
    if re.search(r"\b(?:mas\s+profund[oa]s?|mayor\s+profundidad|maxima\s+profundidad)\b", q):
        res["ordenar_por"] = "prof_desc"
        res["solo_con_profundidad"] = True
    elif re.search(r"\b(?:menos\s+profund[oa]s?|menor\s+profundidad|minima\s+profundidad|mas\s+somera)\b", q):
        res["ordenar_por"] = "prof_asc"
        res["solo_con_profundidad"] = True

    if re.search(r"\b(?:mayor\s+ucs|maximo\s+ucs|ucs\s+mas\s+alto|mas\s+resistente|mayor\s+resistencia)\b", q):
        res["ordenar_por"] = "ucs_desc"
        res["solo_con_ucs"] = True
    elif re.search(r"\b(?:menor\s+ucs|minimo\s+ucs|ucs\s+mas\s+bajo|menos\s+resistente|menor\s+resistencia)\b", q):
        res["ordenar_por"] = "ucs_asc"
        res["solo_con_ucs"] = True

    # 6. Presencia de profundidad / UCS registrados
    if re.search(
        r"\b(?:profundidad(?:es)?\s+registrad[oa]s?|tienen\s+profundidad|con\s+profundidad|"
        r"cuantas\s+minas[^\n]{0,25}profundidad)\b",
        q,
    ):
        res["solo_con_profundidad"] = True

    if re.search(
        r"\b(?:ucs\s+registrad[oa]s?|tienen\s+ucs|con\s+ucs|resistencia\s+registrada|"
        r"cuantas\s+minas[^\n]{0,25}ucs)\b",
        q,
    ):
        res["solo_con_ucs"] = True

    # 7. Límite Top N si se pide explícitamente (ej. "top 5", "las 3 más profundas")
    if res.get("top_n") is None:
        m_top = re.search(r"\b(?:top|primeras?|las|los)\s+(\d{1,2})\s+(?:minas|mas|menos)\b", q)
        if m_top:
            res["top_n"] = int(m_top.group(1))

    # 8. Detección determinista de mina específica contra el CSV conocido
    if not res.get("nombre_mina") and minas_conocidas:
        coincidencias = []
        for mina in minas_conocidas:
            m_norm = normalizar_texto(mina)
            m_core = normalizar_nombre_mina(mina)
            if m_norm and len(m_norm) >= 3 and re.search(rf"\b{re.escape(m_norm)}\b", q):
                coincidencias.append(mina)
            elif m_core and len(m_core) >= 4 and re.search(rf"\b{re.escape(m_core)}\b", q):
                coincidencias.append(mina)
        if coincidencias:
            res["nombre_mina"] = max(coincidencias, key=len)

    return res


def formatear_df_markdown(df: pd.DataFrame) -> str:
    """Convierte un DataFrame a tabla Markdown limpia sin depender de tabulate."""
    if df.empty:
        return "_Sin registros coincidentes._"
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if pd.isna(val) or str(val).strip() == "":
                vals.append("No reportado")
            elif isinstance(val, float):
                vals.append(f"{val:.1f}" if val % 1 else f"{int(val)}")
            else:
                txt = str(val).replace("\n", " ").replace("|", "/")
                vals.append(txt[:160])
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def consultar_tabla_minas(
    df: pd.DataFrame,
    *,
    pregunta: str = "",
    nombre_mina: Optional[str] = None,
    ubicacion: Optional[str] = None,
    prof_min_filtro: Optional[float] = None,
    prof_max_filtro: Optional[float] = None,
    ucs_min_filtro: Optional[float] = None,
    ucs_max_filtro: Optional[float] = None,
    solo_con_profundidad: bool = False,
    solo_con_ucs: bool = False,
    ordenar_por: Optional[str] = None,
    top_n: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Motor tabular determinista en Pandas.
    - Blinda los filtros de texto con .astype(bool) y comprobaciones de work.empty.
    - Aplica .dropna() estricto antes de filtrar u ordenar por profundidad o UCS
      cuando NO se consulta una mina específica (cero alucinaciones por NaN/NR).
    """
    if df.empty:
        return {
            "ok": False,
            "mensaje": "La tabla base_datos_minas.csv está vacía o aún no ha sido generada.",
            "filtros_aplicados": {},
            "estadisticas": {},
            "tabla_markdown": "",
            "filas_resultado": 0,
        }

    args_completos = completar_args_tabla(
        pregunta,
        {
            "nombre_mina": nombre_mina,
            "ubicacion": ubicacion,
            "prof_min_filtro": prof_min_filtro,
            "prof_max_filtro": prof_max_filtro,
            "ucs_min_filtro": ucs_min_filtro,
            "ucs_max_filtro": ucs_max_filtro,
            "solo_con_profundidad": solo_con_profundidad,
            "solo_con_ucs": solo_con_ucs,
            "ordenar_por": ordenar_por,
            "top_n": top_n,
        },
        minas_conocidas=df["Nombre_Mina"].dropna().astype(str).unique().tolist(),
    )

    nombre_mina = args_completos.get("nombre_mina")
    ubicacion = args_completos.get("ubicacion")
    prof_min_filtro = args_completos.get("prof_min_filtro")
    prof_max_filtro = args_completos.get("prof_max_filtro")
    ucs_min_filtro = args_completos.get("ucs_min_filtro")
    ucs_max_filtro = args_completos.get("ucs_max_filtro")
    solo_con_profundidad = bool(args_completos.get("solo_con_profundidad", False))
    solo_con_ucs = bool(args_completos.get("solo_con_ucs", False))
    ordenar_por = args_completos.get("ordenar_por")
    top_n = args_completos.get("top_n")

    minas_unicas_totales = int(
        df["Nombre_Mina"].dropna().map(normalizar_nombre_mina).nunique()
    )
    df_prof_global = df.dropna(subset=["Prof_Min_m", "Prof_Max_m"], how="all")
    df_ucs_global = df.dropna(subset=["UCS_Min_MPa", "UCS_Max_MPa"], how="all")

    work = df.copy()
    filtros_aplicados: Dict[str, Any] = {}

    if nombre_mina:
        filtros_aplicados["nombre_mina"] = nombre_mina
        if not work.empty:
            target_norm = normalizar_texto(nombre_mina)
            target_core = normalizar_nombre_mina(nombre_mina)
            mask = (
                work["Nombre_Mina"]
                .fillna("")
                .map(
                    lambda x: target_norm in normalizar_texto(str(x))
                    or (bool(target_core) and target_core in normalizar_nombre_mina(str(x)))
                )
                .astype(bool)
            )
            work = work.loc[mask]

    if ubicacion:
        filtros_aplicados["ubicacion"] = ubicacion
        if not work.empty:
            ub_norm = normalizar_texto(ubicacion)
            mask_ub = (
                work["Ubicacion"]
                .fillna("")
                .map(lambda x: ub_norm in normalizar_texto(str(x)))
                .astype(bool)
            )
            work = work.loc[mask_ub]

    requiere_prof = (
        solo_con_profundidad
        or prof_min_filtro is not None
        or prof_max_filtro is not None
        or ordenar_por in {"prof_desc", "prof_asc"}
    )
    requiere_ucs = (
        solo_con_ucs
        or ucs_min_filtro is not None
        or ucs_max_filtro is not None
        or ordenar_por in {"ucs_desc", "ucs_asc"}
    )

    if requiere_prof and not nombre_mina:
        filtros_aplicados["dropna_profundidad"] = True
        if not work.empty:
            work = work.dropna(subset=["Prof_Min_m", "Prof_Max_m"], how="all")

    if requiere_ucs and not nombre_mina:
        filtros_aplicados["dropna_ucs"] = True
        if not work.empty:
            work = work.dropna(subset=["UCS_Min_MPa", "UCS_Max_MPa"], how="all")

    if prof_min_filtro is not None:
        filtros_aplicados["prof_min_m"] = float(prof_min_filtro)
        if not work.empty:
            work = work.loc[
                work["Prof_Max_m"].notna() & (work["Prof_Max_m"] >= float(prof_min_filtro))
            ]
    if prof_max_filtro is not None:
        filtros_aplicados["prof_max_m"] = float(prof_max_filtro)
        if not work.empty:
            work = work.loc[
                work["Prof_Min_m"].notna() & (work["Prof_Min_m"] <= float(prof_max_filtro))
            ]

    if ucs_min_filtro is not None:
        filtros_aplicados["ucs_min_mpa"] = float(ucs_min_filtro)
        if not work.empty:
            work = work.loc[
                work["UCS_Max_MPa"].notna() & (work["UCS_Max_MPa"] >= float(ucs_min_filtro))
            ]
    if ucs_max_filtro is not None:
        filtros_aplicados["ucs_max_mpa"] = float(ucs_max_filtro)
        if not work.empty:
            work = work.loc[
                work["UCS_Min_MPa"].notna() & (work["UCS_Min_MPa"] <= float(ucs_max_filtro))
            ]

    if ordenar_por == "prof_desc":
        filtros_aplicados["orden"] = "Profundidad descendente"
        if not work.empty:
            work = work.sort_values(
                by=["Prof_Max_m", "Prof_Min_m"], ascending=[False, False], na_position="last"
            )
    elif ordenar_por == "prof_asc":
        filtros_aplicados["orden"] = "Profundidad ascendente"
        if not work.empty:
            work = work.sort_values(
                by=["Prof_Min_m", "Prof_Max_m"], ascending=[True, True], na_position="last"
            )
    elif ordenar_por == "ucs_desc":
        filtros_aplicados["orden"] = "UCS descendente"
        if not work.empty:
            work = work.sort_values(
                by=["UCS_Max_MPa", "UCS_Min_MPa"], ascending=[False, False], na_position="last"
            )
    elif ordenar_por == "ucs_asc":
        filtros_aplicados["orden"] = "UCS ascendente"
        if not work.empty:
            work = work.sort_values(
                by=["UCS_Min_MPa", "UCS_Max_MPa"], ascending=[True, True], na_position="last"
            )

    total_coincidencias = len(work)
    minas_unicas_filtradas = (
        int(work["Nombre_Mina"].dropna().map(normalizar_nombre_mina).nunique())
        if not work.empty
        else 0
    )

    if top_n is not None and int(top_n) > 0:
        filtros_aplicados["top_n"] = int(top_n)
        work_mostrar = work.head(int(top_n))
    else:
        work_mostrar = work.head(50)

    stats: Dict[str, Any] = {
        "total_registros_base": int(len(df)),
        "total_minas_unicas_base": minas_unicas_totales,
        "minas_con_profundidad_base": int(
            df_prof_global["Nombre_Mina"].dropna().map(normalizar_nombre_mina).nunique()
        ),
        "minas_con_ucs_base": int(
            df_ucs_global["Nombre_Mina"].dropna().map(normalizar_nombre_mina).nunique()
        ),
        "registros_filtrados": int(total_coincidencias),
        "minas_unicas_filtradas": minas_unicas_filtradas,
    }

    if not work.empty and work["Prof_Max_m"].notna().any():
        stats["prof_min_m_resultado"] = round(float(work["Prof_Min_m"].dropna().min()), 2)
        stats["prof_max_m_resultado"] = round(float(work["Prof_Max_m"].dropna().max()), 2)
        stats["prof_mediana_m_resultado"] = round(float(work["Prof_Max_m"].dropna().median()), 2)
    if not work.empty and work["UCS_Max_MPa"].notna().any():
        stats["ucs_min_mpa_resultado"] = round(float(work["UCS_Min_MPa"].dropna().min()), 2)
        stats["ucs_max_mpa_resultado"] = round(float(work["UCS_Max_MPa"].dropna().max()), 2)
        stats["ucs_mediana_mpa_resultado"] = round(float(work["UCS_Max_MPa"].dropna().median()), 2)

    cols_vista = [
        "Nombre_Mina",
        "Ubicacion",
        "Prof_Min_m",
        "Prof_Max_m",
        "UCS_Min_MPa",
        "UCS_Max_MPa",
        "Paper",
        "Pagina",
        "Contexto",
    ]
    tabla_md = formatear_df_markdown(work_mostrar[cols_vista])

    return {
        "ok": True,
        "filtros_aplicados": filtros_aplicados,
        "estadisticas": stats,
        "tabla_markdown": tabla_md,
        "filas_resultado": int(total_coincidencias),
    }


# =============================================================================
# 6. HERRAMIENTA TEÓRICA (PARENT-PAGE RAG + FILTRO POR PAPER + MODO RESUMEN)
# =============================================================================

RE_MODO_RESUMEN = re.compile(
    r"(?i)\b(?:resumen|resume|res[úu]meme|resumir|sintetiza|sintetizar|s[íi]ntesis|"
    r"de\s+qu[ée]\s+trata|qu[ée]\s+trata|idea\s+principal|ideas\s+principales|"
    r"puntos\s+clave|objetivo\s+y\s+conclusiones|overview|summary|summarize)\b"
)

RE_REFERENCIA_PAPER = re.compile(
    r"(?i)\b(?:paper|art[íi]culo|documento|estudio|publicaci[oó]n|trabajo|autores?|"
    r"resumen|resume|res[úu]meme|resumir|sintetiza|sintetizar|s[íi]ntesis|"
    r"de\s+qu[ée]\s+trata|qu[ée]\s+trata|qu[ée]\s+dice\s+el|seg[úu]n)\b"
)

PAPER_MATCH_STOPWORDS = {
    "hazme", "dame", "dime", "para", "como", "sobre", "entre", "desde", "hasta", "cual", "cuales",
    "quien", "quienes", "donde", "cuando", "porque", "paper", "articulo", "documento", "estudio",
    "trabajo", "publicacion", "autores", "autor", "resumen", "resume", "resumeme", "resumir",
    "sintetiza", "sintetizar", "sintesis", "trata", "explica", "explicame", "explicar", "habla",
    "dice", "segun", "principal", "principales", "conclusiones", "puntos", "clave", "este", "esta",
    "estos", "estas", "todo", "toda", "todos", "todas", "mina", "minas", "mineria", "profunda",
    "roca", "rocas", "mecanica", "esfuerzo", "esfuerzos", "sismicidad", "pilar", "pilares",
    "diseno", "soporte", "fortificacion", "metodo", "metodos", "formula", "ecuacion", "criterio",
    "the", "and", "for", "with", "from", "that", "this", "into", "using", "used", "based", "are",
    "they", "deep", "mine", "mines", "mining", "rock", "rocks", "hard", "high", "stress", "stresses",
    "seismic", "seismicity", "hazard", "hazards", "risk", "risks", "underground", "design", "method",
    "methods", "model", "models", "modelling", "analysis", "support", "ground", "cave", "caving",
    "pillar", "pillars", "stope", "stoping", "open", "sublevel", "shaft", "shafts", "control",
    "mitigation", "effect", "effects", "practical", "brief", "major", "study", "case", "data",
    "strength", "dynamic", "dynamics", "rockburst", "rockbursts", "stability", "graph", "associated",
    "management", "practices", "comparison", "experience", "investigation", "numerical", "empirical",
    "behaviour", "behavior", "mass", "masses", "conditions", "issues", "past", "present", "future",
    "dealing", "planning", "knowledge", "geotechnical", "project", "operation", "operations",
    "determination", "interpretation", "capacity", "submitted", "loading", "measurement", "vertical",
    "development", "improve", "back", "full", "technical", "mechanics", "keywords", "abstract",
    "synopsis", "introduction", "review", "committee", "published", "university", "canada",
    "australia", "chile", "sweden", "perth", "vancouver", "sudbury", "ontario", "british",
    "columbia", "centre", "center", "geomechanics", "institute", "engineering", "journal",
    "international", "conference", "proceedings", "elsevier", "sciencedirect", "article", "info",
    "overview", "summary", "summarize",
}


def _tokens_identidad_paper(texto: str) -> set[str]:
    norm = re.sub(r"[^a-z0-9\s]", " ", normalizar_texto(texto))
    return {
        tok
        for tok in norm.split()
        if len(tok) >= 4 and not tok.isdigit() and tok not in PAPER_MATCH_STOPWORDS
    }


def detectar_paper_objetivo(
    pregunta: str,
    papers_indexados: Iterable[str],
    titulos_p1: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """
    Detecta si el usuario nombra explícitamente un paper o autores presentes en los
    nombres de archivo o en los títulos/autores de página 1 (ej. 'lunder' y 'pakalnis'
    -> 'Lunder_Pakalnis_1997_Pillars.pdf').
    """
    papers = sorted({str(p) for p in papers_indexados if p})
    if not papers or not (pregunta or "").strip():
        return None

    q_norm = re.sub(r"[^a-z0-9\s]", " ", normalizar_texto(pregunta))
    q_norm = re.sub(r"\s+", " ", q_norm).strip()
    q_tokens = _tokens_identidad_paper(pregunta)
    tiene_ref_paper = bool(RE_REFERENCIA_PAPER.search(pregunta))

    for paper in papers:
        stem = re.sub(r"\.pdf$", "", paper, flags=re.IGNORECASE)
        stem_norm = re.sub(r"[^a-z0-9\s]", " ", normalizar_texto(stem))
        stem_norm = re.sub(r"\s+", " ", stem_norm).strip()
        if paper.lower() in pregunta.lower() or (len(stem_norm) >= 18 and stem_norm in q_norm):
            return paper

    if not q_tokens:
        return None

    encabezados_p1 = titulos_p1 or {}
    tokens_fname: Dict[str, set[str]] = {}
    tokens_p1: Dict[str, set[str]] = {}
    doc_freq: Dict[str, int] = {}

    for paper in papers:
        stem = re.sub(r"\.pdf$", "", paper, flags=re.IGNORECASE)
        f_toks = _tokens_identidad_paper(stem.replace("_", " "))
        p1_toks = _tokens_identidad_paper(encabezados_p1.get(paper, ""))
        tokens_fname[paper] = f_toks
        tokens_p1[paper] = p1_toks
        for tok in (f_toks | p1_toks):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1

    puntajes: List[Tuple[float, str]] = []
    for paper in papers:
        f_toks = tokens_fname[paper]
        p1_toks = tokens_p1[paper]
        score = 0.0
        for tok in q_tokens:
            in_fn = tok in f_toks
            in_p1 = tok in p1_toks
            if not in_fn and not in_p1:
                continue
            df = doc_freq.get(tok, 1)
            if df == 1:
                score += 4.0 if in_fn else 3.5
            elif df == 2:
                score += 1.5
            else:
                score += 0.3
        if score > 0:
            puntajes.append((score, paper))

    if not puntajes:
        return None

    puntajes.sort(key=lambda x: (-x[0], x[1]))
    best_score, best_paper = puntajes[0]
    second_score = puntajes[1][0] if len(puntajes) > 1 else 0.0

    umbral = 3.5 if tiene_ref_paper else 6.0
    margen_claro = (
        (second_score == 0.0)
        or (best_score >= second_score * 1.4)
        or ((best_score - second_score) >= 2.5)
    )
    if best_score >= umbral and margen_claro:
        return best_paper
    return None


SPANISH_QUERY_STOPWORDS = {
    "que", "es", "son", "el", "la", "los", "las", "de", "del", "en", "un", "una", "unos", "unas",
    "por", "para", "con", "sin", "como", "cual", "cuales", "quien", "quienes", "donde", "cuando",
    "porque", "sobre", "entre", "desde", "hasta", "hacia", "se", "su", "sus", "al", "lo", "le",
    "les", "me", "te", "nos", "fue", "fueron", "era", "tiene", "tienen", "hay", "mas", "muy",
    "pero", "o", "u", "y", "e", "ni", "si", "no", "ya", "esta", "este", "estos", "estas", "ese",
    "esa", "esos", "esas", "eso", "esto", "ser", "estar", "hacer", "puede", "pueden", "significa",
    "define", "explica", "explicame", "explicar", "dime", "dame", "hazme", "resumen", "resume",
    "resumeme", "trata", "habla", "dice", "segun", "numero", "estabilidad", "metodo", "formula",
    "ecuacion", "criterio", "paper", "articulo", "documento", "estudio", "mina", "minas",
}

GLOSARIO_GEOTECNICO_ES_EN: List[Tuple[str, Tuple[str, ...], str]] = [
    (
        r"\b(?:numero\s+de\s+estabilidad|stability\s+number|n\s*')\b",
        ("stability number", "mathews stability number"),
        "stability number Mathews Potvin N' Q' stability graph open stope",
    ),
    (
        r"\b(?:grafico\s+de\s+estabilidad|metodo\s+de\s+estabilidad|stability\s+graph)\b",
        ("stability graph", "mathews stability graph"),
        "stability graph Mathews Potvin stability number hydraulic radius open stope",
    ),
    (
        r"\b(?:radio\s+hidraulico|factor\s+de\s+forma|hydraulic\s+radius)\b",
        ("hydraulic radius", "shape factor"),
        "hydraulic radius shape factor stability graph open stope",
    ),
    (
        r"\b(?:estallidos?\s+de\s+rocas?|rock\s*bursts?)\b",
        ("rockburst", "rock burst"),
        "rockburst rock burst seismic hazard strainburst dynamic loading mitigation",
    ),
    (
        r"\b(?:fractura(?:miento|cion)\s+hidraulic[oa]|hydraulic\s+fracturing)\b",
        ("hydraulic fracturing",),
        "hydraulic fracturing preconditioning mining induced seismicity stress",
    ),
    (
        r"\b(?:formula\s+de\s+confinamiento|resistencia\s+de\s+pilares?|diseno\s+de\s+pilares?|pillar\s+strength|confinement\s+formula)\b",
        ("pillar strength", "confinement formula"),
        "pillar strength confinement formula Lunder Pakalnis UCS hard rock pillars",
    ),
    (
        r"\b(?:soporte\s+dinamico|fortificacion|ground\s+support)\b",
        ("ground support", "dynamic capacity"),
        "ground support dynamic loading capacity energy absorption rockbolt",
    ),
    (
        r"\b(?:esfuerzos?\s+in\s+situ|tensor\s+de\s+esfuerzos?|in\s+situ\s+stress)\b",
        ("in situ stress", "stress tensor"),
        "in situ stress full tensor principal stress measurement weighted ranking",
    ),
    (
        r"\b(?:hundimiento\s+por\s+bloques|mineria\s+por\s+hundimiento|block\s+caving|cave\s+mining)\b",
        ("cave mining", "block caving"),
        "cave mining block caving sublevel caving hazards airblast mudrush",
    ),
    (
        r"\b(?:caserones?\s+abiertos?|sublevel\s+open\s+stoping|open\s+stope)\b",
        ("open stope", "sublevel open stoping"),
        "sublevel open stoping open stope design stability graph dilution",
    ),
    (
        r"\b(?:aguas?\s+subterraneas?|groundwater)\b",
        ("groundwater",),
        "groundwater inflow underground mining dewatering hydrogeology",
    ),
    (
        r"\b(?:peligro\s+sismico|riesgo\s+sismico|sismicidad\s+inducida|seismic\s+hazard|seismic\s+risk)\b",
        ("seismic hazard", "seismic risk"),
        "seismic hazard seismic risk management induced seismicity mine planning",
    ),
    (
        r"\b(?:excavacion\s+de\s+piques?|desarrollo\s+vertical|shaft\s+boring|vertical\s+development)\b",
        ("shaft boring", "vertical development"),
        "shaft boring vertical development mechanical excavation ground support shaft",
    ),
    (
        r"\b(?:compresion\s+uniaxial|resistencia\s+a\s+la\s+compresion|uniaxial\s+compressive\s+strength)\b",
        ("uniaxial compressive strength", "unconfined compressive strength"),
        "uniaxial compressive strength UCS unconfined compressive strength rock mass",
    ),
    (
        r"\b(?:criterio\s+de\s+hoek|hoek\s*[- ]?\s*brown)\b",
        ("hoek brown",),
        "Hoek Brown failure criterion rock mass strength GSI UCS",
    ),
]


def extraer_frases_y_expansiones_geotecnicas(texto: str) -> Tuple[List[str], List[str]]:
    """
    Identifica frases técnicas geomecánicas estándar (ES/EN) para garantizar:
    1) Frases exactas (ej. 'stability number') para el phrase boost en CloudHybridIndex.
    2) Términos técnicos en inglés (ej. 'Mathews', 'Potvin', 'N\'') aun si la traducción LLM se acorta o falla.
    """
    norm = normalizar_texto(texto)
    frases: List[str] = []
    expansiones: List[str] = []
    vistas_f: set[str] = set()
    vistas_e: set[str] = set()
    for patron, ph_tuple, exp_str in GLOSARIO_GEOTECNICO_ES_EN:
        if re.search(patron, norm, flags=re.IGNORECASE):
            for ph in ph_tuple:
                if ph not in vistas_f:
                    vistas_f.add(ph)
                    frases.append(ph)
            if exp_str not in vistas_e:
                vistas_e.add(exp_str)
                expansiones.append(exp_str)
    return frases, expansiones


def _combinar_sin_duplicados_palabras(base: str, extra: str) -> str:
    """Agrega términos técnicos de `extra` que no estén ya presentes en `base`, preservando el orden."""
    if not extra:
        return base.strip()
    if not base:
        return extra.strip()
    base_norm = preprocesar_para_busqueda(base)
    vistos = set(base_norm.split())
    añadidos: List[str] = []
    for tok in extra.split():
        tn = preprocesar_para_busqueda(tok)
        if not tn or tn in vistos:
            continue
        vistos.add(tn)
        añadidos.append(tok)
    return f"{base.strip()} {' '.join(añadidos)}".strip() if añadidos else base.strip()


def _construir_consulta_busqueda_hibrida(consulta_original: str, consulta_en: str) -> str:
    """
    Combina la consulta traducida/expandida al inglés con tokens informativos de la consulta
    original (nombres propios, acrónimos, cifras), filtrando stopwords en español ('el', 'es',
    'que', 'de') para evitar falsos positivos con 'El Teniente' o ruido OCR.
    """
    q_en = (consulta_en or "").strip()
    q_orig = (consulta_original or "").strip()
    if not q_en:
        return q_orig

    vistos_en = set(preprocesar_para_busqueda(q_en).split())
    extras: List[str] = []
    for tok in preprocesar_para_busqueda(q_orig).split():
        if len(tok) < 3 or tok in SPANISH_QUERY_STOPWORDS or tok in vistos_en:
            continue
        vistos_en.add(tok)
        extras.append(tok)
    return f"{q_en} {' '.join(extras)}".strip() if extras else q_en


@st.cache_data(show_spinner=False, max_entries=256)
def traducir_y_expandir_consulta_ingles(consulta: str, _api_key_hash: str, api_key: str) -> str:
    """
    Traduce la consulta al inglés técnico y agrega sinónimos/términos clave de
    mecánica de rocas (con caché) para maximizar la recuperación BM25 + TF-IDF.
    Aplica refuerzo determinista de terminología geotécnica estándar (ej. 'número de estabilidad'
    -> 'stability number Mathews Potvin N\'').
    """
    q = consulta.strip()
    if not q:
        return q
    frases_geo, exp_geo = extraer_frases_y_expansiones_geotecnicas(q)
    expansion_local = " ".join(exp_geo).strip()

    client = obtener_cliente_gemini(api_key)
    trad = ""
    try:
        trad = gemini_generate_text(
            client,
            system_prompt=(
                "Translate the following rock mechanics / mining engineering query into precise technical English "
                "for BM25 + TF-IDF scientific literature retrieval. Put the EXACT primary English technical phrase "
                "FIRST, followed by 4 to 8 closely related domain keywords, author names, or standard acronyms. "
                "Examples:\n"
                "- '¿qué es el número de estabilidad?' -> stability number Mathews Potvin N' Q' stability graph open stope design\n"
                "- '¿cómo funciona el fracturamiento hidráulico?' -> hydraulic fracturing preconditioning induced seismicity stress reduction\n"
                "- 'fórmula de confinamiento de pilares' -> pillar strength confinement formula Lunder Pakalnis UCS hard rock pillars\n"
                "Preserve proper mine names, author names (Mathews, Potvin, Hoek-Brown, Lunder, Pakalnis), and units. "
                "Return ONLY a single clean line of English search terms without quotes, bullets, or explanations."
            ),
            user_prompt=q,
            temperature=0.0,
        )
    except Exception:
        trad = ""

    if trad and expansion_local:
        # Asegura que las frases exactas clave del glosario aparezcan al inicio junto a la traducción LLM
        prefijo = " ".join(ph for ph in frases_geo if ph not in preprocesar_para_busqueda(trad))
        base = f"{prefijo} {trad}".strip() if prefijo else trad
        return _combinar_sin_duplicados_palabras(base, expansion_local)
    if trad:
        return trad
    if expansion_local:
        return expansion_local
    return q


def unir_chunks_sin_solape(chunks: List[str], max_overlap: int = 220) -> str:
    """Reconstruye una página completa eliminando el texto solapado entre chunks consecutivos."""
    if not chunks:
        return ""
    resultado = chunks[0].strip()
    for siguiente in chunks[1:]:
        sig = siguiente.strip()
        if not sig:
            continue
        limite = min(len(resultado), len(sig), max_overlap)
        solape = 0
        for k in range(limite, 19, -1):
            if resultado[-k:] == sig[:k]:
                solape = k
                break
        if solape > 0:
            resultado += sig[solape:]
        else:
            resultado += "\n" + sig
    return resultado


def _construir_contexto_resumen_paper(
    store: CloudHybridIndex,
    paper: str,
    q_en: str,
    max_chars: int = MAX_RAG_SUMMARY_CHARS,
) -> Dict[str, Any]:
    """
    Modo resumen para un paper objetivo específico:
    Recupera en orden las páginas iniciales (título, abstract, introducción), secciones clave
    (metodología, fórmulas, resultados) y conclusiones/resumen final hasta cubrir `max_chars`.
    """
    paginas = store.get_all_pages_for_paper(paper)
    if not paginas:
        return {
            "ok": False,
            "consulta_en": q_en,
            "paper_objetivo": paper,
            "modo_resumen": True,
            "fuentes": [],
            "contexto_rag": "",
            "mensaje": f"No se encontraron páginas indexadas para {paper}.",
        }

    total_chars = sum(len(txt) for _, _, txt in paginas)
    seleccion: List[Tuple[int, str, str]] = []

    if total_chars <= max_chars:
        seleccion = paginas
    else:
        idx_concl: List[int] = []
        idx_clave: List[int] = []
        for idx, (_pnum, sec, txt) in enumerate(paginas):
            if idx <= 1:
                continue
            head_y_txt = f"{sec}\n{txt[:1200]}"
            if idx == len(paginas) - 1 or re.search(
                r"(?i)\b(?:conclusions?|concluding|summary|resumen|final\s+remarks|discussion\s+and\s+conclusions?)\b",
                head_y_txt,
            ):
                idx_concl.append(idx)
            elif re.search(
                r"(?i)\b(?:methodology|method|formula|equation|database|results?|case\s+study|criteria|model|analysis)\b",
                head_y_txt,
            ):
                idx_clave.append(idx)

        elegidos_idx: List[int] = [0]
        if len(paginas) > 1 and (len(paginas) - 1) not in elegidos_idx:
            elegidos_idx.append(len(paginas) - 1)
        for ic in idx_concl:
            if ic not in elegidos_idx:
                elegidos_idx.append(ic)
        if len(paginas) > 2 and 1 not in elegidos_idx:
            elegidos_idx.append(1)
        for ik in idx_clave:
            if ik not in elegidos_idx:
                elegidos_idx.append(ik)
        for idx in range(len(paginas)):
            if idx not in elegidos_idx:
                elegidos_idx.append(idx)

        max_pags_resumen = min(len(paginas), 6)
        indices_ordenados = sorted(elegidos_idx[:max_pags_resumen])

        n_sel = len(indices_ordenados)
        cuota_base = max(1800, max_chars // max(n_sel, 1))
        restante_total = max_chars
        recortes: Dict[int, str] = {}
        pendientes_largas: List[int] = []

        for idx in indices_ordenados:
            txt = paginas[idx][2]
            if len(txt) <= cuota_base:
                recortes[idx] = txt
                restante_total -= len(txt)
            else:
                pendientes_largas.append(idx)

        if pendientes_largas:
            cuota_larga = max(1200, restante_total // len(pendientes_largas))
            for idx in pendientes_largas:
                txt = paginas[idx][2]
                recortes[idx] = (txt[:cuota_larga].rstrip() + "\n[...]") if len(txt) > cuota_larga else txt

        for idx in indices_ordenados:
            pnum, sec, _ = paginas[idx]
            seleccion.append((pnum, sec, recortes[idx]))

    fuentes: List[Dict[str, Any]] = []
    bloques_contexto: List[str] = []
    for pnum, sec, texto_pag in seleccion:
        idx_fuente = len(fuentes) + 1
        fuentes.append(
            {
                "id": idx_fuente,
                "paper": paper,
                "pagina": pnum,
                "seccion": sec,
                "score": 1.0,
            }
        )
        bloques_contexto.append(
            f"[Fuente {idx_fuente}] Paper: {paper} | Página: {pnum} | Sección: {sec}\n"
            f"{texto_pag}"
        )

    return {
        "ok": bool(fuentes),
        "consulta_en": q_en,
        "paper_objetivo": paper,
        "modo_resumen": True,
        "fuentes": fuentes,
        "contexto_rag": "\n\n---\n\n".join(bloques_contexto),
    }


def buscar_teoria_rag(
    consulta: str,
    store: CloudHybridIndex,
    *,
    consulta_en: Optional[str] = None,
    pregunta_original: Optional[str] = None,
    es_seguimiento: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Recuperación híbrida local BM25 + similitud coseno TF-IDF (unigramas + bigramas + boost de
    frases exactas) con Parent-Page Retrieval:
    1. Detecta si el usuario apunta a un paper específico (detectar_paper_objetivo). Solo permite
       heredar el paper del historial cuando la pregunta es explícita o implícitamente de seguimiento.
    2. Si se detecta un paper específico y pide resumirlo, activa el Modo Resumen (16.000 chars).
    3. En otro caso, busca localmente sobre `./rocas_db_cloud/` combinando BM25 + TF-IDF + boost de
       frases exactas (restringido al paper detectado si aplica) y reconstruye hasta 3 páginas
       completas sin solape.
    """
    if store.count() == 0:
        return {
            "ok": False,
            "consulta_en": consulta,
            "paper_objetivo": None,
            "modo_resumen": False,
            "fuentes": [],
            "contexto_rag": "",
            "mensaje": (
                f"El índice BM25 + TF-IDF en `{CLOUD_DB_DIR}` está vacío o no existe. "
                "Ejecuta `python construir_db_cloud.py` en local y súbelo al repositorio."
            ),
        }

    seguimiento_activo = (
        es_seguimiento
        if es_seguimiento is not None
        else (bool(pregunta_original) and es_pregunta_de_seguimiento(pregunta_original))
    )

    # Si la pregunta es conceptual/independiente, evaluar paper objetivo SOLO sobre la pregunta
    # original del usuario para que nunca quede pegado un paper del turno anterior.
    if pregunta_original and not seguimiento_activo:
        texto_deteccion = pregunta_original.strip()
    else:
        texto_deteccion = " ".join(x for x in (pregunta_original, consulta) if x).strip()

    titulos_p1 = store.obtener_titulos_p1()
    paper_objetivo = detectar_paper_objetivo(
        texto_deteccion, store.papers, titulos_p1=titulos_p1
    )
    es_resumen = bool(paper_objetivo and RE_MODO_RESUMEN.search(texto_deteccion))

    q_en = consulta_en or consulta
    frases_exactas, exp_geo = extraer_frases_y_expansiones_geotecnicas(
        f"{pregunta_original or ''} {consulta}"
    )
    if exp_geo:
        q_en = _combinar_sin_duplicados_palabras(q_en, " ".join(exp_geo))

    if paper_objetivo and es_resumen:
        return _construir_contexto_resumen_paper(
            store, paper_objetivo, q_en, max_chars=MAX_RAG_SUMMARY_CHARS
        )

    # Combinar consulta expandida en inglés + tokens útiles de la consulta original (sin stopwords ES)
    query_busqueda = _construir_consulta_busqueda_hibrida(consulta, q_en)
    hits = store.query(
        query_busqueda,
        n_results=MAX_RAG_CANDIDATES,
        paper_filter=paper_objetivo,
        exact_phrases=frases_exactas,
    )
    if not hits:
        return {
            "ok": False,
            "consulta_en": q_en,
            "paper_objetivo": paper_objetivo,
            "modo_resumen": False,
            "fuentes": [],
            "contexto_rag": "",
            "mensaje": "No se encontraron fragmentos relevantes.",
        }

    # Agrupar candidatos por (paper, pagina) conservando el mejor score BM25 + TF-IDF
    mejores_paginas: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for score, ch in hits:
        paper = str(ch.get("paper", "Desconocido"))
        pagina = int(ch.get("pagina", 0))
        seccion = str(ch.get("seccion", "General"))
        clave = (paper, pagina)
        sc = float(score)
        if clave not in mejores_paginas or sc > mejores_paginas[clave]["score"]:
            mejores_paginas[clave] = {
                "paper": paper,
                "pagina": pagina,
                "seccion": seccion,
                "score": sc,
            }

    paginas_ordenadas = sorted(
        mejores_paginas.values(), key=lambda x: x["score"], reverse=True
    )

    fuentes: List[Dict[str, Any]] = []
    bloques_contexto: List[str] = []
    chars_acumulados = 0

    for item in paginas_ordenadas[:MAX_RAG_PAGES]:
        paper = item["paper"]
        pagina = item["pagina"]
        pag_chunks = store.get_page_chunks(paper, pagina)
        texto_pagina = unir_chunks_sin_solape([str(c.get("text") or "") for c in pag_chunks])
        if not texto_pagina:
            continue

        restante = MAX_RAG_CHARS - chars_acumulados
        if restante <= 300:
            break
        if len(texto_pagina) > restante:
            texto_pagina = texto_pagina[:restante].rstrip() + "\n[...]"

        idx_fuente = len(fuentes) + 1
        fuentes.append(
            {
                "id": idx_fuente,
                "paper": paper,
                "pagina": pagina,
                "seccion": item["seccion"],
                "score": round(item["score"], 4),
            }
        )
        bloques_contexto.append(
            f"[Fuente {idx_fuente}] Paper: {paper} | Página: {pagina} | Sección: {item['seccion']}\n"
            f"{texto_pagina}"
        )
        chars_acumulados += len(texto_pagina)

    return {
        "ok": bool(fuentes),
        "consulta_en": q_en,
        "paper_objetivo": paper_objetivo,
        "modo_resumen": False,
        "fuentes": fuentes,
        "contexto_rag": "\n\n---\n\n".join(bloques_contexto),
    }


# =============================================================================
# 7. ENRUTADOR INTELIGENTE Y MEMORIA CONVERSACIONAL (REESCRITURA ANAFÓRICA)
# =============================================================================

RE_ANAFORICA = re.compile(
    r"(?i)(?:"
    # Conectores iniciales explícitos de continuación ('y sus conclusiones', 'y cuáles son', 'pero...')
    r"^\s*(?:y|pero|entonces|ademas|tambien)\s+|"
    # Preguntas elípticas sin sujeto explícito referidas al turno anterior
    r"^\s*(?:cuales?\s+son\s*\??$|cual\s+es\s+su\b|que\s+tal\b|que\s+mas\b|"
    r"de\s+que\s+paper\b|donde\s+(?:esta|queda)\s*\??$|"
    r"que\s+problemas?\s+(?:tiene|presenta|menciona)\b|"
    r"que\s+(?:concluye|conclusiones\s+(?:tiene|saca|presenta)|propone|recomienda|dice|menciona|habla)\b|"
    r"que\s+(?:formulas?|ecuacion(?:es)?|metodologia|minas?)\s+(?:propone|usa|emplea|aplica|presenta|analiza|estudia|incluye|menciona)\b|"
    r"como\s+lo\s+(?:calcula|hace|resuelve|estima|determina|explica)\b|"
    r"cual\s+fue\b|cuanto\s+(?:es|vale|mide)\s*\??$|"
    r"dame\s+mas\b|hablame\s+mas\b|profundiza\b|amplia\b|detalla\b|continua\b|resumelo\b|explicamelo\b)|"
    # Demostrativos / referencias explícitas a entidades mencionadas en el turno anterior
    r"\b(?:ese|esa|esos|esas|este|esta|estos|estas|dicho|dicha|dichos|dichas|mismo|misma)\s+"
    r"(?:paper|articulo|documento|estudio|trabajo|mina|minas|metodo|ecuacion|formula|criterio|grafico|autor|autores|modelo|caso|tema|resultado|resultados)\b|"
    # Referencia definida al documento/autor previo cuando NO nombra uno nuevo ('el paper', 'del artículo', pero NO 'el paper de Mathews')
    r"\b(?:el|del|al|los)\s+(?:paper|articulo|documento|estudio|trabajo|autor|autores)\b(?!\s+(?:de|del|sobre|titulado)\b)|"
    # Pronombres y expresiones de remisión al turno previo
    r"\b(?:la\s+anterior|el\s+anterior|las\s+anteriores|los\s+anteriores|lo\s+anterior|"
    r"explica\s+(?:eso|esto)|sobre\s+(?:eso|esto)|de\s+(?:eso|esto)|ahi|alli)\b|"
    # Posesivos sobre atributos del paper o mina previa
    r"\b(?:su|sus)\s+(?:ucs|profundidad|profundidades|ubicacion|esfuerzos?|conclusion(?:es)?|"
    r"metodologia|resultados?|ecuacion(?:es)?|formulas?|objetivos?|limitacion(?:es)?|"
    r"aplicacion(?:es)?|enfoque|modelo|autor(?:es)?|problemas?|riesgos?|peligros?|"
    r"sismicidad|soporte|fortificacion|metodo|base\s+de\s+datos|datos|casos?|paginas?|titulo|ano|aportes?|contribucion(?:es)?)\b"
    r")"
)

RE_PISTA_TABULAR = re.compile(
    r"(?i)\b(?:cuantas?\s+minas|total\s+de\s+minas|profundidad\s+registrada|ucs\s+registrado|"
    r"mas\s+profund[oa]|menos\s+profund[oa]|mayor\s+ucs|menor\s+ucs|ranking|listar\s+las\s+minas|"
    r"tabla\s+de\s+minas|que\s+profundidad\s+tiene|cual\s+es\s+el\s+ucs|profundidad\s+mayor|"
    r"profundidad\s+menor|ucs\s+mayor|ucs\s+menor|entre\s+\d+\s+y\s+\d+\s*(?:m|km|mpa))\b"
)

RE_PISTA_TEORICA = re.compile(
    r"(?i)\b(?:problemas?|esfuerzos?|stress|estallid|rockburst|sismic|seismic|mathews|potvin|lunder|"
    r"pakalnis|hoek|brown|block\s+caving|sublevel|fortificaci[oó]n|soporte|support|ecuaci[oó]n|"
    r"f[oó]rmula|criterio|mecanismo|estabilidad|stability|inestabilidad|radio\s+hidraulico|"
    r"hydraulic\s+radius|confinamiento|diluci[oó]n|pilares?|pillar|dise[ñn]o|metodolog[íi]a|"
    r"explica|definici[oó]n|que\s+es|que\s+son|por\s+qu[ée]|c[oó]mo\s+funciona|causa|mitigaci[oó]n|"
    r"peligro|resumen|resume|res[úu]meme|sintetiza|de\s+qu[ée]\s+trata|paper|art[íi]culo)\b"
)


RE_NUEVO_PAPER_EXPLICITO = re.compile(
    r"(?i)\b(?:el|del|al|un|una)?\s*(?:paper|articulo|documento|estudio|trabajo)\s+(?:de|del|sobre|titulado)\s+[a-z0-9]"
)


def es_pregunta_de_seguimiento(pregunta: str) -> bool:
    """
    Devuelve True únicamente si la pregunta contiene una referencia explícita o implícita
    al turno anterior (ej. 'ese paper', 'y sus conclusiones', '¿qué más dice?', 'su UCS').
    Las preguntas conceptuales independientes (ej. '¿qué es el número de estabilidad?') o que
    nombran un nuevo paper explícito ('¿qué dice el paper de Kiruna?') devuelven False.
    """
    q_norm = re.sub(r"^[¿¡\s]+", "", normalizar_texto(pregunta)).strip()
    if not q_norm:
        return False
    if RE_NUEVO_PAPER_EXPLICITO.search(q_norm) and not re.search(
        r"\b(?:ese|esa|este|esta|dicho|dicha|anterior|mismo|misma)\b", q_norm
    ):
        return False
    return bool(RE_ANAFORICA.search(q_norm))


def reescribir_pregunta_con_historial(
    pregunta: str,
    historial: List[Dict[str, Any]],
    client: genai.Client,
) -> str:
    """
    Reescribe la pregunta usando los últimos turnos ÚNICAMENTE cuando contiene una referencia
    explícita o implícita al mensaje previo ('ese paper', 'y sus conclusiones', '¿qué más dice?',
    'su UCS'). Si es una pregunta conceptual o temática independiente, se devuelve intacta sin
    heredar el paper ni el autor del turno anterior.
    """
    if not historial or not es_pregunta_de_seguimiento(pregunta):
        return pregunta

    ultimos = historial[-6:]
    contexto_hist = "\n".join(
        f"{'Usuario' if m['role'] == 'user' else 'Asistente'}: {m['content'][:500]}"
        for m in ultimos
    )
    try:
        reescrita = gemini_generate_text(
            client,
            system_prompt=(
                "Reescribe la última pregunta del usuario en español para que sea completamente "
                "autocontenida, resolviendo únicamente pronombres y referencias explícitas o implícitas "
                "al mensaje anterior ('ese paper', 'y sus conclusiones', '¿qué más dice?', 'su UCS', 'esa mina').\n"
                "REGLA CRÍTICA: NUNCA agregues el nombre de un paper, autor o mina del historial si la "
                "pregunta actual es una pregunta conceptual o independiente sobre otro tema (por ejemplo, "
                "'¿qué es el número de estabilidad?' o '¿cómo funciona el block caving?'). "
                "Si la pregunta ya es autocontenida, devuélvela EXACTAMENTE igual sin cambios.\n"
                "Devuelve ÚNICAMENTE la pregunta reescrita, sin explicaciones."
            ),
            user_prompt=f"HISTORIAL:\n{contexto_hist}\n\nPREGUNTA ACTUAL:\n{pregunta}",
            temperature=0.0,
        )
        return reescrita if reescrita else pregunta
    except Exception:
        return pregunta


def enrutar_consulta(
    pregunta: str,
    df_minas: pd.DataFrame,
    client: genai.Client,
) -> Dict[str, Any]:
    """
    Decide si invocar consultar_tabla_minas, buscar_teoria_rag o AMBAS en paralelo.
    Combina Function Calling de Gemini 2.5 Flash con salvaguardas deterministas en regex.
    """
    usar_tabla = False
    usar_rag = False
    args_tabla: Dict[str, Any] = {}
    consulta_rag = pregunta

    try:
        resp = _llamar_gemini_con_reintentos(
            lambda: client.models.generate_content(
                model=LLM_MODEL,
                contents=pregunta,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "Eres el enrutador de un Agente Híbrido de Mecánica de Rocas.\n"
                        "Debes decidir qué herramienta(s) llamar:\n"
                        "- Llama a `consultar_tabla_minas` para preguntas cuantitativas, conteos, rankings, "
                        "filtros por profundidad/UCS o datos tabulares de minas.\n"
                        "- Llama a `buscar_teoria_rag` para teoría geomecánica, ecuaciones, criterios, "
                        "resúmenes de papers, problemas de esfuerzos, sismicidad o contexto técnico.\n"
                        "- Si la pregunta combina datos cuantitativos de minas Y teoría/problemas técnicos "
                        "(por ejemplo: '¿Qué profundidad tiene Kidd Mine y qué problemas de altos esfuerzos presenta?'), "
                        "llama a AMBAS herramientas a la vez."
                    ),
                    temperature=0.0,
                    tools=[_construir_herramientas_gemini()],
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(mode="ANY")
                    ),
                ),
            ),
            etiqueta="enrutar_consulta",
        )
        for call in extraer_function_calls_gemini(resp):
            if call["name"] == "consultar_tabla_minas":
                usar_tabla = True
                args_tabla = call.get("arguments") or {}
            elif call["name"] == "buscar_teoria_rag":
                usar_rag = True
                consulta_rag = (call.get("arguments") or {}).get("consulta") or pregunta
    except Exception as exc:
        logger.warning("Fallback de enrutamiento por regex tras error Gemini: %s", exc)

    q_norm = normalizar_texto(pregunta)
    tiene_pista_tabular = bool(RE_PISTA_TABULAR.search(q_norm))
    tiene_pista_teorica = bool(RE_PISTA_TEORICA.search(q_norm))

    if tiene_pista_tabular and not df_minas.empty:
        usar_tabla = True
    if tiene_pista_teorica:
        usar_rag = True

    if not usar_tabla and not usar_rag:
        usar_rag = True

    if usar_tabla:
        minas_conocidas = (
            df_minas["Nombre_Mina"].dropna().astype(str).unique().tolist()
            if not df_minas.empty
            else []
        )
        args_tabla = completar_args_tabla(pregunta, args_tabla, minas_conocidas=minas_conocidas)

    return {
        "usar_tabla": usar_tabla,
        "usar_rag": usar_rag,
        "args_tabla": args_tabla,
        "consulta_rag": consulta_rag,
    }


def ejecutar_herramientas_plan(
    plan: Dict[str, Any],
    pregunta: str,
    df_minas: pd.DataFrame,
    store: CloudHybridIndex,
    api_key: str,
    *,
    pregunta_usuario: Optional[str] = None,
    es_seguimiento: Optional[bool] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Ejecuta consultar_tabla_minas y/o buscar_teoria_rag.
    Cuando el enrutador selecciona ambas herramientas, las ejecuta en paralelo
    mediante ThreadPoolExecutor.
    """
    res_tabla: Optional[Dict[str, Any]] = None
    res_rag: Optional[Dict[str, Any]] = None

    usar_tabla = plan["usar_tabla"]
    usar_rag = plan["usar_rag"]

    api_key_tag = str(hash(api_key))
    consulta_en = (
        traducir_y_expandir_consulta_ingles(plan["consulta_rag"], api_key_tag, api_key)
        if usar_rag
        else None
    )

    def _run_tabla() -> Dict[str, Any]:
        return consultar_tabla_minas(
            df_minas,
            pregunta=pregunta,
            **{
                k: v
                for k, v in plan["args_tabla"].items()
                if k
                in {
                    "nombre_mina",
                    "ubicacion",
                    "prof_min_filtro",
                    "prof_max_filtro",
                    "ucs_min_filtro",
                    "ucs_max_filtro",
                    "solo_con_profundidad",
                    "solo_con_ucs",
                    "ordenar_por",
                    "top_n",
                }
            },
        )

    def _run_rag() -> Dict[str, Any]:
        return buscar_teoria_rag(
            plan["consulta_rag"],
            store,
            consulta_en=consulta_en,
            pregunta_original=pregunta_usuario if pregunta_usuario is not None else pregunta,
            es_seguimiento=es_seguimiento,
        )

    if usar_tabla and usar_rag:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            fut_tabla = executor.submit(_run_tabla)
            fut_rag = executor.submit(_run_rag)
            res_tabla = fut_tabla.result()
            res_rag = fut_rag.result()
    elif usar_tabla:
        res_tabla = _run_tabla()
    elif usar_rag:
        res_rag = _run_rag()

    return res_tabla, res_rag


def _construir_prompts_respuesta(
    pregunta_original: str,
    pregunta_reescrita: str,
    res_tabla: Optional[Dict[str, Any]],
    res_rag: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    """Construye `(system_prompt, user_prompt)` con el contexto verificado de Pandas y/o RAG."""
    secciones_contexto: List[str] = []

    if res_tabla is not None:
        if res_tabla.get("ok"):
            secciones_contexto.append(
                "=== RESULTADOS DETERMINISTAS DE LA TABLA DE MINAS (PANDAS) ===\n"
                f"Filtros aplicados: {json.dumps(res_tabla['filtros_aplicados'], ensure_ascii=False)}\n"
                f"Estadísticas calculadas en Python: {json.dumps(res_tabla['estadisticas'], ensure_ascii=False)}\n\n"
                f"Tabla de resultados:\n{res_tabla['tabla_markdown']}"
            )
        else:
            secciones_contexto.append(
                f"=== TABLA DE MINAS ===\n{res_tabla.get('mensaje', 'Sin datos disponibles.')}"
            )

    if res_rag is not None:
        if res_rag.get("ok") and res_rag.get("contexto_rag"):
            encabezado_rag = (
                f"=== MODO RESUMEN DEL PAPER OBJETIVO: {res_rag['paper_objetivo']} ===\n"
                "Sintetiza de forma estructurada (Objetivo, Metodología/Base de datos, Ecuaciones/Resultados clave y Conclusiones) "
                "usando exclusivamente estas páginas del documento y citando [Fuente n].\n\n"
                if res_rag.get("modo_resumen") and res_rag.get("paper_objetivo")
                else "=== DOCUMENTOS CIENTÍFICOS RECUPERADOS (PARENT-PAGE RAG) ===\n"
            )
            secciones_contexto.append(f"{encabezado_rag}{res_rag['contexto_rag']}")
        else:
            secciones_contexto.append(
                "=== DOCUMENTOS CIENTÍFICOS RECUPERADOS ===\n"
                f"{res_rag.get('mensaje', 'No se recuperaron páginas relevantes para esta parte de la consulta.')}"
            )

    contexto_total = "\n\n".join(secciones_contexto)

    system_prompt = (
        "Eres un Ingeniero Senior Especialista en Mecánica de Rocas. Responde siempre en español claro, "
        "técnico y preciso, basándote EXCLUSIVAMENTE en el contexto proporcionado.\n"
        "REGLAS ESTRICTAS:\n"
        "1. Si hay resultados de Pandas (Tabla de Minas): respeta al 100% los conteos, mínimos, máximos "
        "y medianas calculados en Python. NO recalcules, NO inventes valores no reportados y cita siempre "
        "el Paper y la Página de cada dato tabular.\n"
        "2. Si hay documentos recuperados (RAG): cita cada afirmación técnica con [Fuente n] "
        "(correspondiente a la etiqueta [Fuente 1], [Fuente 2], etc.).\n"
        "3. Si alguna parte de la pregunta no aparece en la tabla ni en los documentos recuperados, "
        "declara explícitamente que esa información no está disponible en los documentos analizados.\n"
        "4. Mantén las ecuaciones y criterios geomecánicos (Mathews, Lunder & Pakalnis, Hoek-Brown, etc.) "
        "con total fidelidad a las fuentes."
    )

    user_prompt = (
        f"Pregunta del usuario: {pregunta_original}\n"
        + (
            f"Pregunta desambiguada con historial: {pregunta_reescrita}\n"
            if pregunta_reescrita != pregunta_original
            else ""
        )
        + f"\nCONTEXTO VERIFICADO:\n{contexto_total}"
    )
    return system_prompt, user_prompt


def generar_respuesta_stream(
    pregunta_original: str,
    pregunta_reescrita: str,
    res_tabla: Optional[Dict[str, Any]],
    res_rag: Optional[Dict[str, Any]],
    client: genai.Client,
) -> Generator[str, None, None]:
    """
    Genera la respuesta final en español con streaming token a token usando Gemini.
    Propaga excepciones transitorias (ej. 503 UNAVAILABLE a mitad del stream) para que el
    contenedor pueda limpiar el texto parcial y reintentar de forma limpia.
    """
    system_prompt, user_prompt = _construir_prompts_respuesta(
        pregunta_original, pregunta_reescrita, res_tabla, res_rag
    )
    stream = client.models.generate_content_stream(
        model=LLM_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.15,
        ),
    )
    for chunk in stream:
        token = getattr(chunk, "text", None) or ""
        if token:
            yield token


def renderizar_respuesta_stream_con_reintentos(
    pregunta_original: str,
    pregunta_reescrita: str,
    res_tabla: Optional[Dict[str, Any]],
    res_rag: Optional[Dict[str, Any]],
    client: genai.Client,
    *,
    sleep_fn: Any = time.sleep,
) -> str:
    """
    Renderiza la respuesta en streaming dentro de un contenedor limpio de Streamlit con hasta
    3 reintentos automáticos (espera progresiva de 2s, 4s y 8s) ante errores 503 UNAVAILABLE
    o sobrecarga temporal. Si falla a mitad del streaming, borra el texto incompleto, muestra
    un aviso breve de estado y regenera la respuesta desde cero. Nunca expone errores crudos.
    """
    aviso_placeholder = st.empty()
    texto_placeholder = st.empty()
    total_reintentos = len(API_RETRY_DELAYS_S)

    for intento in range(total_reintentos + 1):
        acumulado = ""
        try:
            for token in generar_respuesta_stream(
                pregunta_original,
                pregunta_reescrita,
                res_tabla,
                res_rag,
                client,
            ):
                acumulado += token
                texto_placeholder.markdown(acumulado + "▌")

            aviso_placeholder.empty()
            if acumulado.strip():
                texto_placeholder.markdown(acumulado)
                return acumulado
            texto_placeholder.warning(MENSAJE_SERVIDOR_OCUPADO)
            return MENSAJE_SERVIDOR_OCUPADO
        except Exception as exc:
            logger.warning(
                "[stream] Interrupción en intento %d/%d (%s): %s",
                intento + 1,
                total_reintentos + 1,
                type(exc).__name__,
                str(exc)[:240],
            )
            # Limpiar inmediatamente cualquier texto parcial renderizado antes de reintentar o avisar
            texto_placeholder.empty()

            if _es_error_reintentable_gemini(exc) and intento < total_reintentos:
                espera = API_RETRY_DELAYS_S[intento]
                aviso_placeholder.info(
                    f"⏳ Servidor ocupado temporalmente, reintentando ({intento + 1}/{total_reintentos})..."
                )
                sleep_fn(espera)
                aviso_placeholder.empty()
                continue

            aviso_placeholder.empty()
            mensaje_final = (
                MENSAJE_SERVIDOR_OCUPADO
                if _es_error_reintentable_gemini(exc)
                else MENSAJE_ERROR_GENERICO
            )
            texto_placeholder.warning(mensaje_final)
            return mensaje_final

    aviso_placeholder.empty()
    texto_placeholder.warning(MENSAJE_SERVIDOR_OCUPADO)
    return MENSAJE_SERVIDOR_OCUPADO


# =============================================================================
# 8. RECURSOS CACHEADOS DE STREAMLIT
# =============================================================================


@st.cache_resource(show_spinner="Cargando índice local BM25 + TF-IDF...")
def obtener_store_cloud() -> CloudHybridIndex:
    return CloudHybridIndex.from_disk(CLOUD_DB_DIR)


@st.cache_data(show_spinner=False)
def obtener_df_minas_cacheado(csv_mtime: float) -> pd.DataFrame:
    _ = csv_mtime
    return cargar_csv_minas(CSV_PATH)


def etiqueta_herramienta(usar_tabla: bool, usar_rag: bool) -> str:
    if usar_tabla and usar_rag:
        return "🔀 Híbrido: Tabla Determinista (Pandas) + RAG Teórico (Parent-Page)"
    if usar_tabla:
        return "📊 Tabla Determinista (Pandas)"
    return "📚 RAG Teórico (Parent-Page)"


# =============================================================================
# 9. INTERFAZ DE USUARIO EN STREAMLIT (MODO SOLO LECTURA)
# =============================================================================


def renderizar_fuentes_expander(meta: Dict[str, Any]) -> None:
    """Renderiza el desplegable 'Fuentes y Herramientas utilizadas' en cada respuesta."""
    with st.expander("Fuentes y Herramientas utilizadas", expanded=False):
        st.markdown(f"**Herramienta:** {meta.get('herramienta', 'N/A')}")
        if meta.get("pregunta_reescrita") and meta.get("pregunta_reescrita") != meta.get("pregunta_original"):
            st.markdown(f"**Pregunta reescrita (memoria):** `{meta['pregunta_reescrita']}`")

        res_tabla = meta.get("res_tabla")
        if res_tabla:
            st.markdown("**Filtros aplicados (CSV / Pandas):**")
            filtros = res_tabla.get("filtros_aplicados") or {}
            st.json(filtros if filtros else {"filtro": "Consulta general sin restricciones"})
            if res_tabla.get("estadisticas"):
                st.markdown("**Resumen estadístico (Python):**")
                st.json(res_tabla["estadisticas"])

        res_rag = meta.get("res_rag")
        if res_rag:
            if res_rag.get("paper_objetivo"):
                modo_lbl = (
                    "Resumen estructurado del documento"
                    if res_rag.get("modo_resumen")
                    else "Búsqueda restringida al paper"
                )
                st.markdown(f"**Paper objetivo detectado:** `{res_rag['paper_objetivo']}` *({modo_lbl})*")
            st.markdown(f"**Consulta traducida/expandida (EN):** `{res_rag.get('consulta_en', '')}`")
            fuentes = res_rag.get("fuentes") or []
            if fuentes:
                st.markdown("**Páginas completas recuperadas (Parent-Page RAG):**")
                for f in fuentes:
                    st.markdown(
                        f"- **[Fuente {f['id']}]** `{f['paper']}` — Página **{f['pagina']}** "
                        f"*(Sección: {f['seccion']} | Score BM25+TF-IDF: {f['score']})*"
                    )
            else:
                st.info("No se recuperaron páginas relevantes en la colección vectorial.")


def main() -> None:
    st.set_page_config(
        page_title="Agente Híbrido de Mecánica de Rocas",
        page_icon="🪨",
        layout="wide",
    )

    if "mensajes" not in st.session_state:
        st.session_state.mensajes = []

    api_key = obtener_gemini_api_key()
    store = obtener_store_cloud()
    csv_mtime = CSV_PATH.stat().st_mtime if CSV_PATH.exists() else 0.0
    df_minas = obtener_df_minas_cacheado(csv_mtime)

    total_chunks = store.count()
    papers_indexados = store.papers

    minas_unicas = (
        int(df_minas["Nombre_Mina"].dropna().map(normalizar_nombre_mina).nunique())
        if not df_minas.empty
        else 0
    )
    minas_con_prof = (
        int(
            df_minas.dropna(subset=["Prof_Min_m", "Prof_Max_m"], how="all")["Nombre_Mina"]
            .dropna()
            .map(normalizar_nombre_mina)
            .nunique()
        )
        if not df_minas.empty
        else 0
    )
    minas_con_ucs = (
        int(
            df_minas.dropna(subset=["UCS_Min_MPa", "UCS_Max_MPa"], how="all")["Nombre_Mina"]
            .dropna()
            .map(normalizar_nombre_mina)
            .nunique()
        )
        if not df_minas.empty
        else 0
    )

    # -------------------------------------------------------------------------
    # BARRA LATERAL (SOLO LECTURA)
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("🪨 Panel de Control")
        st.caption(
            f"LLM: `{LLM_MODEL}` | Índice: `BM25 + TF-IDF` ({store.bm25_terms:,} / {store.tfidf_terms:,} términos)"
        )

        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Chunks indexados", f"{total_chunks:,}")
        col_m2.metric("Papers indexados", len(papers_indexados))

        col_m3, col_m4 = st.columns(2)
        col_m3.metric("Minas únicas", minas_unicas)
        col_m4.metric("Con profundidad", minas_con_prof)

        st.metric("Minas con UCS registrado", minas_con_ucs)

        st.divider()
        with st.expander("📋 Vista previa de base_datos_minas.csv", expanded=False):
            if df_minas.empty:
                st.info("No se encontró `base_datos_minas.csv` o está vacío.")
            else:
                st.dataframe(df_minas, use_container_width=True, hide_index=True)

        st.divider()
        if st.button("🧹 Limpiar chat", use_container_width=True):
            st.session_state.mensajes = []
            st.rerun()

    # -------------------------------------------------------------------------
    # ÁREA PRINCIPAL DE CHAT
    # -------------------------------------------------------------------------
    st.title("🪨 Agente Híbrido de IA para Mecánica de Rocas")
    st.caption(
        "Consultas tabulares deterministas (Pandas) + RAG científico con Parent-Page Retrieval "
        "y búsqueda local BM25 + TF-IDF impulsado por Gemini."
    )

    if not api_key:
        st.error(
            "Falta configurar `GEMINI_API_KEY`. En Streamlit Community Cloud agrégala en "
            "**Settings → Secrets** (`GEMINI_API_KEY = \"...\"`) o como variable de entorno en local."
        )
        st.stop()

    if total_chunks == 0:
        st.warning(
            f"No se encontró el índice BM25 + TF-IDF en `{CLOUD_DB_DIR}`. Las consultas tabulares "
            "funcionarán con `base_datos_minas.csv`, pero para activar el RAG teórico ejecuta "
            "`python construir_db_cloud.py` en local y sube la carpeta `rocas_db_cloud/`."
        )

    client = obtener_cliente_gemini(api_key)

    for msg in st.session_state.mensajes:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("meta"):
                st.caption(msg["meta"].get("herramienta", ""))
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("meta"):
                renderizar_fuentes_expander(msg["meta"])

    if pregunta_usuario := st.chat_input(
        "Ej.: ¿Cuántas minas superan los 1000 m de profundidad? o Hazme un resumen del paper de Lunder y Pakalnis"
    ):
        st.session_state.mensajes.append({"role": "user", "content": pregunta_usuario})
        with st.chat_message("user"):
            st.markdown(pregunta_usuario)

        with st.chat_message("assistant"):
            historial_previo = st.session_state.mensajes[:-1]
            with st.status("Analizando consulta y ejecutando herramientas...", expanded=False) as status:
                pregunta_es_seguimiento = bool(historial_previo) and es_pregunta_de_seguimiento(
                    pregunta_usuario
                )
                pregunta_reescrita = (
                    reescribir_pregunta_con_historial(pregunta_usuario, historial_previo, client)
                    if pregunta_es_seguimiento
                    else pregunta_usuario
                )
                plan = enrutar_consulta(pregunta_reescrita, df_minas, client)
                etiqueta = etiqueta_herramienta(plan["usar_tabla"], plan["usar_rag"])
                status.update(label=f"Ejecutando: {etiqueta}", state="running")

                res_tabla, res_rag = ejecutar_herramientas_plan(
                    plan,
                    pregunta_reescrita,
                    df_minas,
                    store,
                    api_key,
                    pregunta_usuario=pregunta_usuario,
                    es_seguimiento=pregunta_es_seguimiento,
                )
                status.update(label=f"Completado: {etiqueta}", state="complete")

            st.caption(etiqueta)
            respuesta_texto = renderizar_respuesta_stream_con_reintentos(
                pregunta_usuario,
                pregunta_reescrita,
                res_tabla,
                res_rag,
                client,
            )

            meta_respuesta = {
                "herramienta": etiqueta,
                "pregunta_original": pregunta_usuario,
                "pregunta_reescrita": pregunta_reescrita,
                "res_tabla": res_tabla,
                "res_rag": res_rag,
            }
            renderizar_fuentes_expander(meta_respuesta)

        st.session_state.mensajes.append(
            {
                "role": "assistant",
                "content": respuesta_texto,
                "meta": meta_respuesta,
            }
        )


if __name__ == "__main__":
    main()
