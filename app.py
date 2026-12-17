import ast
import hashlib
import io
import json
import math
import os
import random
import re
import ssl
import time
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import urllib3
from pypdf import PdfReader
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==============================================================================
# 1. Single Source of Truth：12 家金控名單與 6 大永續評分構面
#    （build_index.py 會透過 ast.parse 直接讀取這兩個字典，請保持字面值結構）
# ==============================================================================

COMPANIES = {
    "2880.TW": "華南金",
    "2881.TW": "富邦金",
    "2882.TW": "國泰金",
    "2883.TW": "凱基金",
    "2884.TW": "玉山金",
    "2885.TW": "元大金",
    "2886.TW": "兆豐金",
    "2887.TW": "台新金",
    "2889.TW": "國票金",
    "2890.TW": "永豐金",
    "2891.TW": "中信金",
    "2892.TW": "第一金",
}

RUBRIC = {
    "PCAF 方法學": {
        "query": "PCAF 碳會計金融合作夥伴關係 投融資碳排放計算方法學 資料品質分數 Data Quality Score 資產類別",
        "keywords": [
            "PCAF",
            "碳會計金融合作夥伴",
            "資料品質",
            "Data Quality",
            "re:PCAF.{0,20}(方法|品質|分數|[1-5]分)",
        ],
    },
    "投融資碳排揭露": {
        "query": "範疇三 類別15 投融資組合 溫室氣體排放量 tCO2e 融資碳排 投資碳排 碳強度 WACI",
        "keywords": [
            "範疇三",
            "類別15",
            "Category 15",
            "投融資",
            "融資碳排",
            "投資碳排",
            "tCO2e",
            "WACI",
            "re:(投融資|融資|投資).{0,15}(碳排|排放量).{0,20}\d+",
        ],
    },
    "盤查覆蓋率": {
        "query": "投融資組合 碳盤查 覆蓋率 資產涵蓋比例 納入計算 投融資餘額占比 資產規模",
        "keywords": [
            "覆蓋率",
            "涵蓋率",
            "涵蓋比例",
            "盤查比例",
            "re:(覆蓋率|涵蓋率|比例|占比).{0,15}\d+(\.\d+)?%",
        ],
    },
    "第三方確信": {
        "query": "會計師 有限確信 合理確信 ISO 14064 第三方查證 獨立確信報告 ISAE 3000 AA1000",
        "keywords": [
            "有限確信",
            "合理確信",
            "第三方查證",
            "第三方確信",
            "ISO 14064",
            "ISAE 3000",
            "AA1000",
            "會計師",
        ],
    },
    "減碳目標": {
        "query": "SBTi 科學基礎減碳目標 2050 淨零排放 投融資減碳目標 近期目標 2030 減量路徑",
        "keywords": [
            "SBTi",
            "科學基礎減碳",
            "淨零",
            "2050",
            "2030",
            "減碳目標",
            "re:(2030|2040|2050).{0,15}(淨零|減碳|減量)",
        ],
    },
    "轉型機制": {
        "query": "高碳排產業 撤資 燃煤 煤炭 授信限制 議合 內部碳定價 綠色金融 轉型金融 排除清單",
        "keywords": [
            "撤資",
            "燃煤",
            "煤炭",
            "議合",
            "內部碳定價",
            "排除清單",
            "高碳排",
            "轉型金融",
            "綠色授信",
        ],
    },
}

OFFICIAL_ESG_URLS = {
    "2880.TW": "https://www.hnfhc.com.tw/",
    "2881.TW": "https://www.fubon.com/financialholdings/citizenship/report.html",
    "2882.TW": "https://www.cathayholdings.com/holdings/esg/report",
    "2883.TW": "https://www.kgi.com/zh-tw/csr/report",
    "2884.TW": "https://www.esunfhc.com/zh-tw/esg/report",
    "2885.TW": "https://www.yuanta.com/TW/ESG/Report",
    "2886.TW": "https://www.megaholdings.com.tw/tc/csr_report.aspx",
    "2887.TW": "https://www.taishinholdings.com.tw/csr/report",
    "2889.TW": "https://www.ibf.com.tw/",
    "2890.TW": "https://csr.sinopac.com/",
    "2891.TW": "https://www.ctbcholding.com/content/dam/twholdings/file/esg/",
    "2892.TW": "https://www.firstholding.com.tw/sites/firstholding/ESG/Report",
}

REPORTS_INDEX_PATH = "reports_index.csv"
SCORES_DB_PATH = "scores_db.csv"
QUERY_VECTORS_PATH = "query_vectors.json"
REPORTS_DIR = "reports"

SCORES_DB_COLUMNS = [
    "年度", "代碼", "公司", "檢索模式", "模型",
    "構面", "分數", "說明", "佐證類型", "原文佐證", "更新時間"
]

SCORE_TABLE_COLUMNS = [
    "排名",
    "年度",
    "代碼",
    "公司",
    "PCAF 方法學",
    "投融資碳排揭露",
    "盤查覆蓋率",
    "第三方確信",
    "減碳目標",
    "轉型機制",
    "總分(平均)",
]

# 相容舊版資料庫與 query_vectors.json 的構面名稱別名對應
DIM_NAME_MAP = {
    "投融資碳排揭露(範疇三類別15)": "投融資碳排揭露",
}

# ==============================================================================
# 2. 頁面設定與跨工作階段快取資源
# ==============================================================================

st.set_page_config(
    page_title="臺灣金融業永續報告書評分比較平台",
    page_icon="🌿",
    layout="wide",
)


@st.cache_resource
def get_shared_caches():
    """跨使用者共用的 LRU 全文快取（最多 40 份）與 LLM MD5 記憶體快取。"""
    return {
        "text_cache": OrderedDict(),   # key: (ticker, year, source_id) -> {"text": str, "pages": int}
        "llm_cache": {},               # key: (company, dim, model, md5_hash) -> dict
        "tfidf_cache": OrderedDict(),  # key: (ticker, year, md5_hash) -> (chunks, vec, mat)
    }


SHARED = get_shared_caches()
TEXT_CACHE_MAX = 40


def _get_secret(key, default=""):
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


# ==============================================================================
# 3. 文本清洗、URL 正規化、PDF 下載與解析
# ==============================================================================

_BAD_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd\ue000-\uf8ff]")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _BAD_CHARS.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_url(url: str) -> str:
    """將 Google Drive / Dropbox 分享連結轉換為直接下載連結。"""
    if not url:
        return ""
    url = url.strip()
    m_gd = re.search(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)", url)
    if m_gd:
        return f"https://drive.google.com/uc?export=download&id={m_gd.group(1)}"
    m_gd2 = re.search(r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)", url)
    if m_gd2:
        return f"https://drive.google.com/uc?export=download&id={m_gd2.group(1)}"
    if "dropbox.com" in url:
        if "dl=0" in url:
            return url.replace("dl=0", "dl=1")
        if "dl=1" not in url:
            sep = "&" if "?" in url else "?"
            return f"{url}{sep}dl=1"
    return url


class _TLSAdapter(requests.adapters.HTTPAdapter):
    """相容台灣部分企業官網憑證缺少 Subject Key Identifier 的 SSL 設定。"""
    def init_poolmanager(self, *args, **kwargs):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        try:
            ctx.set_ciphers("DEFAULT@SECLEVEL=1")
        except Exception:
            pass
        kwargs["ssl_context"] = ctx
        return super().init_poolmanager(*args, **kwargs)


def fetch_pdf(url: str, timeout: int = 45) -> bytes:
    target = normalize_url(url)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
    }
    if "todayir.com" in target or "ctbcholding" in target:
        headers["Referer"] = "https://www.ctbcholding.com/"

    try:
        resp = requests.get(target, headers=headers, timeout=timeout, allow_redirects=True)
        resp.raise_for_status()
        return resp.content
    except requests.exceptions.SSLError:
        sess = requests.Session()
        sess.mount("https://", _TLSAdapter())
        resp = sess.get(target, headers=headers, timeout=timeout, verify=False, allow_redirects=True)
        resp.raise_for_status()
        return resp.content


def extract_pdf_pages(pdf_bytes: bytes):
    """逐頁抽取文字並加上 [pN] 頁碼標記，回傳 (合併全文, 總頁數)。"""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)
    page_blocks = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = clean_text(raw)
        if cleaned:
            page_blocks.append(f"[p{idx}] {cleaned}")
    return "\n\n".join(page_blocks), total_pages


def get_report_text(ticker: str, year: str, url: str = "", local_path: str = "", raw_bytes: bytes = None):
    """取得報告書全文（含 LRU 快取），回傳 (text, page_count, error_msg)。"""
    cache_key = (ticker, str(year), local_path or url or "uploaded")
    lru = SHARED["text_cache"]
    if raw_bytes is None and cache_key in lru:
        lru.move_to_end(cache_key)
        return lru[cache_key]["text"], lru[cache_key]["pages"], ""

    try:
        if raw_bytes is not None:
            pdf_data = raw_bytes
        elif local_path and os.path.exists(local_path):
            with open(local_path, "rb") as f:
                pdf_data = f.read()
        elif url:
            pdf_data = fetch_pdf(url)
        else:
            return "", 0, "無可用的 PDF 網址或本機檔案"

        if not pdf_data.startswith(b"%PDF") and b"%PDF" not in pdf_data[:1024]:
            return "", 0, "下載內容非有效 PDF 檔案（可能被官網導向網頁）"

        full_text, n_pages = extract_pdf_pages(pdf_data)
        if not full_text.strip():
            return "", n_pages, "PDF 無法抽取出文字（可能為純掃描圖片型 PDF）"

        lru[cache_key] = {"text": full_text, "pages": n_pages}
        lru.move_to_end(cache_key)
        while len(lru) > TEXT_CACHE_MAX:
            lru.popitem(last=False)
        return full_text, n_pages, ""
    except Exception as e:
        return "", 0, f"{type(e).__name__}: {str(e)[:120]}"


def load_texts_parallel(tasks: list, workers: int = 3):
    """平行下載與解析多份 PDF，tasks 為 [(ticker, year, url, local_path), ...]。"""
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {
            ex.submit(get_report_text, t, y, u, lp): (t, y)
            for (t, y, u, lp) in tasks
        }
        for fut in as_completed(fut_map):
            t, y = fut_map[fut]
            results[(t, y)] = fut.result()
    return results


# ==============================================================================
# 4. 官網即時爬蟲與搜尋備援
# ==============================================================================

class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.scripts = []
        self._cur_href = None
        self._cur_text = []

    def handle_starttag(self, tag, attrs):
        attr_dict = dict(attrs)
        if tag == "a" and "href" in attr_dict:
            self._cur_href = attr_dict["href"]
            self._cur_text = []
        elif tag == "script" and "src" in attr_dict:
            self.scripts.append(attr_dict["src"])

    def handle_data(self, data):
        if self._cur_href is not None:
            self._cur_text.append(data.strip())

    def handle_endtag(self, tag):
        if tag == "a" and self._cur_href is not None:
            self.links.append((self._cur_href, " ".join(self._cur_text).strip()))
            self._cur_href = None
            self._cur_text = []


def crawl_report_page(page_url: str, target_year: str):
    """爬取金控官網永續頁面（含同網域 script 動態連結），篩選並排序 PDF 連結。"""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"}
    try:
        sess = requests.Session()
        sess.mount("https://", _TLSAdapter())
        resp = sess.get(page_url, headers=headers, timeout=20, verify=False)
        html = resp.text
    except Exception:
        return []

    parser = _LinkParser()
    parser.feed(html)
    candidates = list(parser.links)

    base_domain = urlparse(page_url).netloc
    for s_src in parser.scripts[:5]:
        s_url = urljoin(page_url, s_src)
        if urlparse(s_url).netloc == base_domain:
            try:
                js_txt = sess.get(s_url, headers=headers, timeout=10, verify=False).text
                for m in re.findall(r'["\']([^"\']+?\.pdf(?:\?[^"\']*)?)["\']', js_txt, re.I):
                    candidates.append((m, "JS動態連結"))
            except Exception:
                pass

    roc_year = str(int(target_year) - 1911) if str(target_year).isdigit() else ""
    scored_links = []
    seen = set()
    for href, label in candidates:
        full_u = urljoin(page_url, href)
        if full_u in seen:
            continue
        seen.add(full_u)
        combo = f"{full_u} {label}".lower()
        if ".pdf" not in combo and "download" not in combo and "report" not in combo:
            continue
        score = 0
        if ".pdf" in full_u.lower():
            score += 5
        if str(target_year) in combo or (roc_year and roc_year in combo):
            score += 10
        if any(k in combo for k in ["永續", "esg", "csr", "sustainability", "報告書"]):
            score += 6
        if any(k in combo for k in ["英文", "english", "_en"]):
            score -= 3
        if score >= 8:
            scored_links.append((score, label or os.path.basename(urlparse(full_u).path), full_u))

    scored_links.sort(key=lambda x: x[0], reverse=True)
    return [{"title": t, "url": u, "score": s} for s, t, u in scored_links[:8]]


def search_reports(company_name: str, target_year: str, domain: str = ""):
    """官網爬蟲無結果時的搜尋引擎備援（Serper API 優先，否則使用 DuckDuckGo）。"""
    q = f"{company_name} {target_year} 永續報告書 filetype:pdf"
    if domain:
        q = f"site:{domain} {q}"

    serper_key = _get_secret("SERPER_API_KEY")
    results = []
    if serper_key:
        try:
            r = requests.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                json={"q": q, "num": 6},
                timeout=15,
            )
            for item in r.json().get("organic", []):
                results.append({"title": item.get("title", ""), "url": item.get("link", "")})
            return results
        except Exception:
            pass

    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            for item in ddgs.text(q, max_results=6):
                results.append({"title": item.get("title", ""), "url": item.get("href", "")})
    except Exception:
        pass
    return results


# ==============================================================================
# 5. CSV 資料庫管理（reports_index.csv 與 scores_db.csv）
# ==============================================================================

def load_library() -> pd.DataFrame:
    """合併 reports_index.csv 與本機 reports/ 資料夾（本機檔案優先）。"""
    rows = []
    if os.path.exists(REPORTS_INDEX_PATH):
        try:
            df = pd.read_csv(REPORTS_INDEX_PATH, dtype=str).fillna("")
            for _, r in df.iterrows():
                t = r.get("ticker", "").strip()
                if not t:
                    continue
                y = str(r.get("year", "")).strip()
                u = r.get("url", "").strip()
                lp = r.get("local_path", "").strip()
                if not lp:
                    guess = os.path.join(REPORTS_DIR, f"{t}_{y}.pdf")
                    if os.path.exists(guess):
                        lp = guess
                rows.append({
                    "ticker": t,
                    "company": COMPANIES.get(t, r.get("company", t)),
                    "year": y,
                    "url": u,
                    "local_path": lp,
                })
        except Exception:
            pass

    if os.path.isdir(REPORTS_DIR):
        existing = {(r["ticker"], r["year"]) for r in rows}
        for fname in os.listdir(REPORTS_DIR):
            m = re.match(r"^(\d{4}\.TW)_(\d{4})\.pdf$", fname, re.I)
            if m:
                t, y = m.group(1).upper(), m.group(2)
                if (t, y) not in existing:
                    rows.append({
                        "ticker": t,
                        "company": COMPANIES.get(t, t),
                        "year": y,
                        "url": "",
                        "local_path": os.path.join(REPORTS_DIR, fname),
                    })
    return pd.DataFrame(rows)


def load_scores_db() -> pd.DataFrame:
    if os.path.exists(SCORES_DB_PATH):
        try:
            df = pd.read_csv(SCORES_DB_PATH, dtype={"年度": str, "代碼": str})
            if not df.empty:
                df["分數"] = pd.to_numeric(df["分數"], errors="coerce").fillna(0.0)
                if "構面" in df.columns:
                    df["構面"] = df["構面"].astype(str).str.strip().replace(DIM_NAME_MAP)
                return df.fillna("")
        except Exception:
            pass
    return pd.DataFrame(columns=SCORES_DB_COLUMNS)


def save_scores_db(new_records: list) -> pd.DataFrame:
    """將新評分紀錄合併寫回 scores_db.csv（同年度、代碼、檢索模式、模型、構面自動覆蓋更新）。"""
    old_df = load_scores_db()
    new_df = pd.DataFrame(new_records, columns=SCORES_DB_COLUMNS)
    if old_df.empty:
        merged = new_df
    else:
        combined = pd.concat([old_df, new_df], ignore_index=True)
        merged = combined.drop_duplicates(
            subset=["年度", "代碼", "檢索模式", "模型", "構面"],
            keep="last",
        )
    merged.to_csv(SCORES_DB_PATH, index=False, encoding="utf-8-sig")
    return merged


def db_complete(db_df: pd.DataFrame, year: str, ticker: str, mode: str, model_name: str) -> bool:
    sub = db_df[
        (db_df["年度"] == str(year))
        & (db_df["代碼"] == ticker)
        & (db_df["檢索模式"] == mode)
        & (db_df["模型"] == model_name)
    ]
    return set(RUBRIC.keys()).issubset(set(sub["構面"].tolist()))


# ==============================================================================
# 6. 雙軌 RAG 檢索（TF-IDF vs Qdrant 向量）與規則基準（rule_score）
# ==============================================================================

_PAGE_TAG_RE = re.compile(r"\[p\d+\]")
_PUNCT_RE = re.compile(r"[^\w\s\u4e00-\u9fff]")


def _strip_punct(s: str) -> str:
    s = _PAGE_TAG_RE.sub(" ", s)
    s = _PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def split_paragraphs(full_text: str, size: int = 500, overlap: int = 50) -> list:
    """將帶有 [pN] 的全文切為保留頁碼的檢索片段。"""
    chunks = []
    cur_page = 1
    for block in full_text.split("\n\n"):
        m = re.match(r"^\[p(\d+)\]\s*(.*)$", block, re.S)
        if m:
            cur_page = int(m.group(1))
            body = m.group(2).strip()
        else:
            body = block.strip()
        if not body:
            continue
        start = 0
        while start < len(body):
            piece = body[start : start + size].strip()
            if piece:
                chunks.append(f"[p{cur_page}] {piece}")
            if start + size >= len(body):
                break
            start += max(1, size - overlap)
    return chunks


def make_tfidf(chunks: list):
    clean_docs = [_strip_punct(c) for c in chunks]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=1)
    mat = vec.fit_transform(clean_docs)
    return vec, mat


def retrieve_fast(chunks: list, vec, mat, query: str, top_k: int = 5, min_sim: float = 0.0):
    q_vec = vec.transform([_strip_punct(query)])
    sims = cosine_similarity(q_vec, mat).ravel()
    order = np.argsort(-sims)
    picked = []
    for idx in order:
        sc = float(sims[idx])
        if sc < min_sim:
            break
        picked.append((chunks[idx], sc))
        if len(picked) >= top_k:
            break
    return picked


def _infer_query_prefix(model_name: str) -> str:
    m = str(model_name or "").lower()
    if "nomic" in m:
        return "search_query: "
    if "e5" in m:
        return "query: "
    return ""


@st.cache_data(show_spinner=False)
def load_query_vectors_meta() -> dict:
    """讀取 query_vectors.json，同時修正舊版把 dict 當作 vector 傳入 Qdrant 的格式問題。"""
    meta = {
        "model": "nomic-ai/nomic-embed-text-v1.5",
        "query_prefix": "search_query: ",
        "queries": {},
    }
    if not os.path.exists(QUERY_VECTORS_PATH):
        return meta
    try:
        with open(QUERY_VECTORS_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            if raw.get("model"):
                meta["model"] = str(raw["model"])
            if "query_prefix" in raw and raw["query_prefix"] is not None:
                meta["query_prefix"] = str(raw["query_prefix"])
            else:
                meta["query_prefix"] = _infer_query_prefix(meta["model"])
            q_map = raw.get("queries", raw)
            parsed = {}
            for k, v in q_map.items():
                if isinstance(v, dict) and "vector" in v:
                    parsed[DIM_NAME_MAP.get(k, k)] = v["vector"]
                elif isinstance(v, list):
                    parsed[DIM_NAME_MAP.get(k, k)] = v
            meta["queries"] = parsed
    except Exception:
        pass
    return meta


def load_query_vectors() -> dict:
    """回傳 {構面名稱: float向量 list}。"""
    return load_query_vectors_meta().get("queries", {})


@st.cache_resource(show_spinner=False)
def get_qdrant_client(qdrant_url: str, qdrant_key: str):
    """快取 QdrantClient 連線，避免每次提問都重新建立物件。"""
    from qdrant_client import QdrantClient
    return QdrantClient(url=qdrant_url, api_key=qdrant_key, timeout=20)


@st.cache_resource(show_spinner="正在載入語意向量模型（首次啟動約需 20–40 秒）...")
def get_embedder(model_name: str):
    """懶載入與 build_index.py 相同的 SentenceTransformer 模型。"""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, trust_remote_code=True)


def embed_query_live(
    query_text: str,
    embed_model: str = "",
    query_prefix: str = None,
    embed_api_url: str = "",
    embed_api_key: str = "",
    embed_api_model: str = "",
):
    """
    將使用者的提問即時轉成向量（與 build_index.py 同模型、同前綴、L2 正規化）。
    若已設定 EMBED_API_URL，優先走外部 OpenAI 相容 /embeddings API（省雲端 RAM）；
    否則使用本機懶載入的 SentenceTransformer。
    回傳：(list[float] 或 None, error_msg)
    """
    q = (query_text or "").strip()
    if not q:
        return None, "提問內容為空，無法進行向量化。"

    qv_meta = load_query_vectors_meta()
    target_model = (embed_model or "").strip() or qv_meta["model"]
    prefix = qv_meta["query_prefix"] if query_prefix is None else query_prefix
    if not prefix and embed_model:
        prefix = _infer_query_prefix(target_model)
    full_input = f"{prefix}{q}"

    # 路徑 1：外部 OpenAI 相容 Embeddings API（選填，免在免費雲端載入 PyTorch）
    if embed_api_url:
        try:
            headers = {"Content-Type": "application/json"}
            if embed_api_key:
                headers["Authorization"] = f"Bearer {embed_api_key}"
            api_payload = {
                "model": (embed_api_model or "").strip() or target_model,
                "input": [full_input],
            }
            resp = requests.post(embed_api_url, headers=headers, json=api_payload, timeout=30)
            if resp.status_code >= 400:
                return None, f"Embedding API 請求失敗（HTTP {resp.status_code}）：{resp.text[:120]}"
            body = resp.json()
            vec = np.asarray(body["data"][0]["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            return vec.tolist(), ""
        except Exception as e:
            return None, f"Embedding API 錯誤：{type(e).__name__}: {str(e)[:120]}"

    # 路徑 2：本機 / Streamlit Cloud 內建載入 SentenceTransformer（與 build_index.py 100% 同源）
    try:
        embedder = get_embedder(target_model)
        vec = embedder.encode([full_input], normalize_embeddings=True, show_progress_bar=False)[0]
        return vec.tolist(), ""
    except ImportError as e:
        return (
            None,
            f"缺少向量模型套件（{e}）。請確認 requirements.txt 已安裝 sentence-transformers 與 einops，"
            "或在 Secrets 設定 EMBED_API_URL 改用外部向量化服務。",
        )
    except Exception as e:
        return None, f"提問向量化失敗：{type(e).__name__}: {str(e)[:120]}"


def query_qdrant_with_vector(
    ticker: str,
    year: str,
    query_vec: list,
    qdrant_url: str,
    qdrant_key: str,
    collection: str,
    top_k: int = 10,
    score_threshold: float = 0.65,
    probe_max_if_empty: bool = False,
):
    """
    以任意查詢向量向 Qdrant 檢索特定公司與年度的片段，並強制套用 score_threshold。
    回傳：(picked=[(chunk, score), ...], max_score_or_None, error_msg)
    注意：probe_max_if_empty=True 時，僅在 0 命中時額外查詢最高數值供診斷顯示，絕不將未達標原文傳給 LLM。
    """
    if not qdrant_url or not qdrant_key:
        return [], None, "尚未設定 Qdrant URL 或 API Key"
    if not query_vec or not isinstance(query_vec, list):
        return [], None, "查詢向量格式不正確（需為數值 list）"

    try:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        client = get_qdrant_client(qdrant_url, qdrant_key)
        q_filter = Filter(
            must=[
                FieldCondition(key="ticker", match=MatchValue(value=ticker)),
                FieldCondition(key="year", match=MatchValue(value=str(year))),
            ]
        )
        res = client.query_points(
            collection_name=collection,
            query=query_vec,
            query_filter=q_filter,
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )
        picked = []
        for pt in res.points:
            pl = pt.payload or {}
            pno = pl.get("page", "?")
            txt = pl.get("text", "")
            picked.append((f"[p{pno}] {txt}", float(pt.score)))

        max_score = picked[0][1] if picked else None
        if not picked and probe_max_if_empty:
            probe = client.query_points(
                collection_name=collection,
                query=query_vec,
                query_filter=q_filter,
                limit=1,
                with_payload=False,
            )
            if probe.points:
                max_score = float(probe.points[0].score)
        return picked, max_score, ""
    except Exception as e:
        return [], None, f"Qdrant 查詢錯誤：{type(e).__name__}: {str(e)[:120]}"


def vector_retrieve(
    ticker: str,
    year: str,
    dim: str,
    qdrant_url: str,
    qdrant_key: str,
    collection: str,
    top_k: int = 10,
    score_threshold: float = 0.65,
):
    """讀取離線預計算的 query_vectors.json，向 Qdrant Cloud 查詢構面最相關片段（步驟 2 評分用）。"""
    qvecs = load_query_vectors()
    if dim not in qvecs:
        return [], "query_vectors.json 缺少該構面向量，請先執行 build_index.py"
    picked, _, err = query_qdrant_with_vector(
        ticker, year, qvecs[dim], qdrant_url, qdrant_key, collection,
        top_k=top_k, score_threshold=score_threshold, probe_max_if_empty=False,
    )
    return picked, err


def retrieve_tfidf_cached(
    ticker: str,
    year: str,
    full_text: str,
    query_text: str,
    top_k: int = 5,
    min_sim: float = 0.06,
):
    """以快取的 TF-IDF 矩陣即時搜尋已載入的整本 PDF，並回傳最高相似度供門檻診斷。"""
    if not full_text:
        return [], None
    txt_hash = hashlib.md5(full_text.encode("utf-8")).hexdigest()
    cache_key = (ticker, str(year), txt_hash)
    tf_cache = SHARED["tfidf_cache"]
    if cache_key in tf_cache:
        tf_cache.move_to_end(cache_key)
        chunks, vec, mat = tf_cache[cache_key]
    else:
        chunks = split_paragraphs(full_text, size=500, overlap=50)
        if not chunks:
            return [], None
        vec, mat = make_tfidf(chunks)
        tf_cache[cache_key] = (chunks, vec, mat)
        tf_cache.move_to_end(cache_key)
        while len(tf_cache) > 20:
            tf_cache.popitem(last=False)

    q_vec = vec.transform([_strip_punct(query_text)])
    sims = cosine_similarity(q_vec, mat).ravel()
    if len(sims) == 0:
        return [], None
    order = np.argsort(-sims)
    max_score = float(sims[order[0]])
    picked = []
    for idx in order:
        sc = float(sims[idx])
        if sc < min_sim or sc <= 0.0:
            break
        picked.append((chunks[idx], sc))
        if len(picked) >= top_k:
            break
    return picked, max_score


def rule_score(chunks: list, keywords: list):
    """確定性關鍵詞與正規表示式計分基準（作為 LLM 額度耗盡或逾時的保底分數）。"""
    if not chunks:
        return 0.0, "無檢索段落", ""

    matched_kw = set()
    matched_snippets = []
    for ch in chunks:
        hit = False
        for kw in keywords:
            if kw.startswith("re:"):
                pat = kw[3:]
                if re.search(pat, ch, re.I):
                    matched_kw.add(kw)
                    hit = True
            elif re.fullmatch(r"[A-Za-z0-9 _-]+", kw):
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(kw)}(?![A-Za-z0-9])", ch, re.I):
                    matched_kw.add(kw)
                    hit = True
            else:
                if kw in ch:
                    matched_kw.add(kw)
                    hit = True
        if hit:
            matched_snippets.append(ch[:300])

    ratio = len(matched_kw) / max(1, len(keywords))
    sc = round(min(5.0, ratio * 5.0), 1)
    reason = f"規則基準命中 {len(matched_kw)}/{len(keywords)} 項關鍵指標" if matched_kw else "未命中關鍵指標"
    return sc, reason, "\n---\n".join(matched_snippets[:3])


# ==============================================================================
# 7. LLM 嚴格佐證評分、智慧限流重試與互動實績問答
# ==============================================================================

def llm_review(
    company_name: str,
    dim_name: str,
    chunks: list,
    endpoint: str,
    token: str,
    model_name: str,
    reasoning_effort: str = "low",
    max_retries: int = 3,
):
    """呼叫 LLM 依據 [pN] 原文片段給出 0-5 分與引用頁碼，含 MD5 快取與 429 分流重試。"""
    joined = "\n\n".join(chunks)
    md5_key = hashlib.md5(joined.encode("utf-8")).hexdigest()
    cache_id = (company_name, dim_name, model_name, md5_key)
    if cache_id in SHARED["llm_cache"]:
        return SHARED["llm_cache"][cache_id], None

    prompt = (
        f"你是金融業永續報告書評鑑助理。以下是 {company_name} 永續報告書中與『{dim_name}』相關的原文片段，"
        "每段開頭的 [pN] 代表 PDF 第 N 頁。\n"
        "1. 只能根據提供的片段評分，不可使用片段以外的知識或自行推測。\n"
        "2. 片段中沒有相關證據時，score 必須是 0，reason 寫「根據目前資料無法判斷」。\n"
        "3. 評分標準：0=完全沒有證據；1-2=只有概略提及；3-4=有具體做法或數據；5=完整揭露，且有數據、方法與查證。\n"
        "4. reason 用一句話說明依據，並在 pages 列出你引用的頁碼。\n\n"
        '請只回傳 JSON：{"score": 0-5 的數字, "reason": "一句話理由", "pages": [頁碼數字]}\n\n'
        f"原文片段：\n{joined}"
    )

    payload = {
        "model": model_name,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }
    if reasoning_effort and "gpt-oss" in str(model_name).lower():
        payload["reasoning_effort"] = reasoning_effort

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    last_err = ""

    for attempt in range(max_retries):
        try:
            resp = requests.post(endpoint, headers=headers, json=payload, timeout=55)
            if resp.status_code == 429:
                err_txt = resp.text
                if re.search(r"per\s*day|RPD|TPD|daily", err_txt, re.I):
                    return None, "DAILY_QUOTA_EXCEEDED"
                wait_s = (2 ** attempt) * 2.5 + random.uniform(0.3, 1.2)
                m_sec = re.search(r"try again in (\d+(?:\.\d+)?)s", err_txt, re.I)
                if m_sec:
                    wait_s = min(20.0, float(m_sec.group(1)) + 0.5)
                time.sleep(wait_s)
                last_err = "HTTP 429 RPM/TPM 限流"
                continue
            if resp.status_code >= 400:
                last_err = f"HTTP {resp.status_code}: {resp.text[:100]}"
                time.sleep(1.5)
                continue

            raw_content = resp.json()["choices"][0]["message"]["content"].strip()
            m_json = re.search(r"\{.*\}", raw_content, re.S)
            if not m_json:
                last_err = "回傳非 JSON 格式"
                continue
            parsed = json.loads(m_json.group(0))
            sc = max(0.0, min(5.0, float(parsed.get("score", 0))))
            reason = str(parsed.get("reason", "")).strip() or "無說明"
            pages = [int(p) for p in parsed.get("pages", []) if str(p).isdigit()]
            res_obj = {"score": sc, "reason": reason, "pages": pages}
            SHARED["llm_cache"][cache_id] = res_obj
            return res_obj, None
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:80]}"
            time.sleep(1.5)

    return None, last_err or "LLM 呼叫失敗"


def build_qa_context(company_names: list, target_dims: list) -> str:
    """組合單家或多家金控的原文佐證上下文；多家對比時自動控管單段字數以防超出 Token 上限。"""
    ev_df = st.session_state.get("evidence", pd.DataFrame())
    full_ev = st.session_state.get("full_evidence", {})
    is_live = st.session_state.get("scored_mode") != "db"
    is_multi = len(company_names) > 1

    company_blocks = []
    for comp in company_names:
        dim_blocks = []
        for dim in target_dims:
            sub = ev_df[(ev_df["公司"] == comp) & (ev_df["構面"] == dim)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            header = f"【構面：{dim}】（評分：{r['分數']}/5分｜狀態：{r['佐證類型']}）\n初評摘要：{r['說明']}"
            if is_live and (comp, dim) in full_ev:
                chunks = full_ev[(comp, dim)][:2] if is_multi else full_ev[(comp, dim)]
                raw_txt = "\n".join(chunks)
            else:
                raw_txt = str(r["原文佐證"]) if str(r["原文佐證"]).strip() else "（無原文片段）"
            dim_blocks.append(f"{header}\n原文片段：\n{raw_txt}")
        company_blocks.append(f"==================== 【{comp}】 ====================\n" + "\n\n".join(dim_blocks))
    return "\n\n".join(company_blocks)


QA_REFUSAL_MSG = (
    "此問題超出目前所選永續報告書的檢索範圍，或在已載入的報告書中找不到達到相似度門檻的相關段落；"
    "本問答僅能依據報告書原文回答，無法回答外部常識或其他無關主題。"
)


def _extract_page_num(chunk_text: str):
    m = re.match(r"^\[p(\d+)\]", chunk_text or "")
    return int(m.group(1)) if m else None


def retrieve_qa_context(
    company_names: list,
    year: str,
    search_query: str,
    use_vec: bool,
    qdrant_url: str = "",
    qdrant_key: str = "",
    qdrant_col: str = "esg_report_chunks",
    vec_top_k: int = 10,
    score_threshold: float = 0.65,
    tfidf_top_k: int = 6,
    tfidf_min_sim: float = 0.06,
    embed_model: str = "",
    embed_api_url: str = "",
    embed_api_key: str = "",
    embed_api_model: str = "",
):
    """
    針對使用者當次提問執行「即時檢索」：
    - 向量模式：重新向量化提問 → 重新查詢 Qdrant（依 ticker + year 過濾）→ 強制檢查 score_threshold。
    - TF-IDF 模式：以快取 TF-IDF 矩陣重新搜尋已載入的整本 PDF → 強制檢查 min_sim。
    失敗時一律 Fail Closed（不放行交給 LLM）。
    """
    name_to_ticker = {v: k for k, v in COMPANIES.items()}
    meta = {
        "mode": "Qdrant 向量檢索" if use_vec else "TF-IDF 全文檢索",
        "search_query": search_query,
        "top_k": int(vec_top_k if use_vec else tfidf_top_k),
        "threshold": float(score_threshold if use_vec else tfidf_min_sim),
        "valid_pages": {},
        "retrieved": {},
        "max_scores": {},
        "errors": {},
        "missing_companies": [],
        "total_hits": 0,
        "fatal_error": "",
        "blocked": False,
        "llm_called": False,
    }

    if use_vec:
        if not qdrant_url or not qdrant_key:
            meta["fatal_error"] = "尚未設定 Qdrant URL 或 API Key，無法執行即時向量檢索（已攔截，未呼叫 LLM）。"
            return "", meta
        q_vec, e_err = embed_query_live(
            search_query,
            embed_model=embed_model,
            embed_api_url=embed_api_url,
            embed_api_key=embed_api_key,
            embed_api_model=embed_api_model,
        )
        if e_err or not q_vec:
            meta["fatal_error"] = f"{e_err or '無法產生提問向量'}（已攔截，未呼叫 LLM）"
            return "", meta

        blocks = []
        for comp in company_names:
            ticker = name_to_ticker.get(comp, "")
            if not ticker:
                meta["missing_companies"].append(comp)
                meta["valid_pages"][comp] = set()
                meta["retrieved"][comp] = []
                continue
            picked, max_sc, q_err = query_qdrant_with_vector(
                ticker=ticker,
                year=str(year),
                query_vec=q_vec,
                qdrant_url=qdrant_url,
                qdrant_key=qdrant_key,
                collection=qdrant_col,
                top_k=vec_top_k,
                score_threshold=score_threshold,
                probe_max_if_empty=True,
            )
            meta["max_scores"][comp] = max_sc
            meta["retrieved"][comp] = picked
            if q_err:
                meta["errors"][comp] = q_err
                meta["valid_pages"][comp] = set()
                blocks.append(f"==================== 【{comp}】 ====================\n（Qdrant 查詢失敗：{q_err}）")
                continue

            pages = {p for ch, _ in picked if (p := _extract_page_num(ch)) is not None}
            meta["valid_pages"][comp] = pages
            meta["total_hits"] += len(picked)
            if not picked:
                blocks.append(
                    f"==================== 【{comp}】 ====================\n"
                    f"（沒有任何段落達到語意相似度門檻 {score_threshold:.2f}）"
                )
            else:
                chunk_lines = [f"[相似度 {sc:.3f}] {ch}" for ch, sc in picked]
                blocks.append(f"==================== 【{comp}】 ====================\n" + "\n\n".join(chunk_lines))

        if len(meta["errors"]) == len(company_names):
            first_err = next(iter(meta["errors"].values()))
            meta["fatal_error"] = f"Qdrant 查詢失敗：{first_err}（已攔截，未呼叫 LLM）"
        return "\n\n".join(blocks), meta

    # TF-IDF 全文即時檢索
    loaded_texts = st.session_state.get("loaded_texts", {})
    blocks = []
    for comp in company_names:
        ticker = name_to_ticker.get(comp, "")
        full_txt = loaded_texts.get(ticker, "")
        if not full_txt:
            meta["missing_companies"].append(comp)
            meta["valid_pages"][comp] = set()
            meta["retrieved"][comp] = []
            meta["max_scores"][comp] = None
            blocks.append(f"==================== 【{comp}】 ====================\n（尚未載入整本 PDF 檔案）")
            continue

        picked, max_sc = retrieve_tfidf_cached(
            ticker, str(year), full_txt, search_query, top_k=tfidf_top_k, min_sim=tfidf_min_sim
        )
        meta["max_scores"][comp] = max_sc
        meta["retrieved"][comp] = picked
        pages = {p for ch, _ in picked if (p := _extract_page_num(ch)) is not None}
        meta["valid_pages"][comp] = pages
        meta["total_hits"] += len(picked)
        if not picked:
            blocks.append(
                f"==================== 【{comp}】 ====================\n"
                f"（沒有任何段落達到字元相似度門檻 {tfidf_min_sim:.2f}）"
            )
        else:
            chunk_lines = [f"[相似度 {sc:.3f}] {ch}" for ch, sc in picked]
            blocks.append(f"==================== 【{comp}】 ====================\n" + "\n\n".join(chunk_lines))

    if len(meta["missing_companies"]) == len(company_names):
        meta["fatal_error"] = (
            f"目前在 TF-IDF 模式下尚未載入「{'、'.join(company_names)}」的整本 PDF 檔案。"
            "請先回到「步驟 1」載入 PDF，或將側邊欄切換至「向量檢索模式（Qdrant Cloud）」以即時查詢已建立索引的報告書。"
        )
    return "\n\n".join(blocks), meta


def _verify_citations(answer: str, company_names: list, valid_pages: dict) -> list:
    """分開核對每家公司引用的 PDF 頁碼是否真的出現在該公司本次檢索到的片段內。"""
    warnings = []
    if not answer or not company_names:
        return warnings

    comp_union = "|".join(re.escape(c) for c in company_names)
    pat_pair = re.compile(rf"[（(]\s*({comp_union})\s*[，,]\s*PDF\s*第\s*([\d、,\s]+)\s*頁")
    bad_by_comp = {}
    matched_spans = []
    for m in pat_pair.finditer(answer):
        comp, p_str = m.group(1), m.group(2)
        matched_spans.append(m.span())
        allowed = valid_pages.get(comp, set())
        for p in re.findall(r"\d+", p_str):
            p_int = int(p)
            if p_int not in allowed:
                bad_by_comp.setdefault(comp, set()).add(p_int)

    # 單家模式下，也檢查未寫公司名稱的「PDF 第 N 頁」
    if len(company_names) == 1:
        comp = company_names[0]
        allowed = valid_pages.get(comp, set())
        for m in re.finditer(r"PDF\s*第\s*(\d+)\s*頁", answer):
            if any(s <= m.start() < e for s, e in matched_spans):
                continue
            p_int = int(m.group(1))
            if p_int not in allowed:
                bad_by_comp.setdefault(comp, set()).add(p_int)

    for comp, bad_pages in bad_by_comp.items():
        warnings.append(f"{comp}：{sorted(bad_pages)}")
    return warnings


def ask_company_qa(
    company_names: list,
    year: str,
    target_dims: list,
    chat_history: list,
    user_question: str,
    endpoint: str,
    token: str,
    model_name: str,
    reasoning_effort: str = "low",
    *,
    search_query: str = None,
    use_vec: bool = True,
    qdrant_url: str = "",
    qdrant_key: str = "",
    qdrant_col: str = "esg_report_chunks",
    vec_top_k: int = 10,
    score_threshold: float = 0.65,
    tfidf_top_k: int = 6,
    tfidf_min_sim: float = 0.06,
    embed_model: str = "",
    embed_api_url: str = "",
    embed_api_key: str = "",
    embed_api_model: str = "",
):
    """
    先針對提問即時檢索（重新向量化 + 重搜 Qdrant + 檢查 score_threshold，或 TF-IDF 重搜整本 PDF），
    若無段落達標則直接攔截（不呼叫 LLM）；達標才將本次檢索片段交給 LLM 回答並逐家驗證頁碼。
    回傳：(answer_str, meta_dict)
    """
    effective_q = (search_query or user_question).strip()
    context_text, meta = retrieve_qa_context(
        company_names=company_names,
        year=year,
        search_query=effective_q,
        use_vec=use_vec,
        qdrant_url=qdrant_url,
        qdrant_key=qdrant_key,
        qdrant_col=qdrant_col,
        vec_top_k=vec_top_k,
        score_threshold=score_threshold,
        tfidf_top_k=tfidf_top_k,
        tfidf_min_sim=tfidf_min_sim,
        embed_model=embed_model,
        embed_api_url=embed_api_url,
        embed_api_key=embed_api_key,
        embed_api_model=embed_api_model,
    )

    # 【硬性攔截 1】設定錯誤 / 向量化失敗 / 缺少檔案 → Fail Closed，不呼叫 LLM
    if meta["fatal_error"]:
        meta["blocked"] = True
        return f"⚠️ {meta['fatal_error']}", meta

    # 【硬性攔截 2】所有公司都 0 段落達到相似度門檻 → 直接拒答，完全不呼叫 LLM
    if meta["total_hits"] == 0:
        meta["blocked"] = True
        score_notes = []
        for comp in company_names:
            ms = meta["max_scores"].get(comp)
            if comp in meta["missing_companies"]:
                score_notes.append(f"{comp} 未載入")
            elif ms is None:
                score_notes.append(f"{comp} 無候選段落")
            else:
                score_notes.append(f"{comp} 最高 {ms:.3f}")
        diag = (
            f"\n\n> 🛡️ **已於檢索層攔截（未呼叫 LLM）** ｜ 模式：{meta['mode']} ｜ "
            f"門檻：`{meta['threshold']:.2f}` ｜ {' ｜ '.join(score_notes)}"
        )
        return QA_REFUSAL_MSG + diag, meta

    is_multi = len(company_names) > 1
    target_label = "、".join(company_names)

    if is_multi:
        role_instruction = (
            f"你是臺灣金融業永續報告書比較分析專家。使用者正在橫向對比「{target_label}（{year} 年度）」的永續報告書揭露實績。\n"
            "請嚴格遵守以下原則回答：\n"
            "1. 【絕對忠於本次檢索原文】：只能根據下方提供的各家『本次即時檢索原文片段』回答，嚴禁腦補、引用外部知識，或回答與報告書無關的問題（如常識、地理、寫程式）。\n"
            f"2. 【無關或片段未提及一律拒答】：若整個問題與下方片段無關或沒有足夠證據回答，請**只**輸出這一句話，不可補充任何其他解釋：\n{QA_REFUSAL_MSG}\n"
            "3. 【聚焦實質差異對比】：重點比較這幾家金控「真正做到的具體制度、執行深度、量化數據（tCO2e、覆蓋率 %）、方法學（PCAF、SBTi）與第三方查證」有何不同；明確指出誰已有具體落實、誰僅停留在政策宣示或缺乏證據。\n"
            "4. 【強制公司與頁碼雙重溯源】：每一項事實後方，務必同時標註公司與頁碼，例如（玉山金，PDF 第 42 頁），且頁碼必須來自該公司原文開頭的 [pN] 標記。若某家公司無達標片段或未提及細節，寫明「該公司本次檢索片段未提及」。\n"
            "5. 建議先用「Markdown 比較表」呈現核心差異，再用條列式補充關鍵細節。\n\n"
        )
    else:
        comp = company_names[0]
        role_instruction = (
            f"你是臺灣金融業永續報告書深度分析助理。使用者正在查詢「{comp}（{year} 年度）」的永續報告書揭露實績。\n"
            "請嚴格遵守以下原則回答：\n"
            "1. 【絕對忠於本次檢索原文】：只能根據下方提供的『本次即時檢索原文片段』回答，嚴禁腦補、引用外部知識，或回答與報告書無關的問題（如常識、地理、寫程式）。\n"
            f"2. 【無關或片段未提及一律拒答】：若整個問題與下方片段無關或沒有足夠證據回答，請**只**輸出這一句話，不可補充任何其他解釋：\n{QA_REFUSAL_MSG}\n"
            "3. 【區分實績與空話】：重點提煉該金控「真正做到的具體行動、已建立的制度、量化數據（如 tCO2e、覆蓋率 %）、採用的方法學（如 PCAF、SBTi）或第三方查證」。若原文僅有未來願景或原則性宣示，請明確指出「目前僅有政策方向，尚未見具體量化成果」。\n"
            "4. 【強制頁碼溯源】：每項具體作為後方，務必標註出處頁碼，例如（PDF 第 42 頁），且頁碼必須來自原文開頭的 [pN] 標記。\n"
            "5. 請使用條列式重點與粗體字清楚排版，方便閱讀。\n\n"
        )

    sys_prompt = role_instruction + f"以下是針對本次提問即時檢索且通過相似度門檻的原文片段：\n{context_text}"

    messages = [{"role": "system", "content": sys_prompt}]
    # 只帶入未被攔截、且屬於正常問答的歷史對話（避免無關或拒答紀錄干擾模型）
    clean_hist = [
        m for m in chat_history
        if not m.get("meta", {}).get("blocked") and not m.get("meta", {}).get("llm_refused")
    ]
    for m in clean_hist[-6:]:
        messages.append({"role": m["role"], "content": m["content"]})

    guarded_user_q = (
        f"使用者問題：{user_question}\n\n"
        "【作答前強制檢查】只能根據系統資料中本次檢索到的報告書片段回答；"
        f"若片段內容不足以回答，或問題與報告書無關，請**只**回覆：\n{QA_REFUSAL_MSG}"
    )
    messages.append({"role": "user", "content": guarded_user_q})

    payload = {"model": model_name, "temperature": 0, "messages": messages}
    if reasoning_effort and "gpt-oss" in str(model_name).lower():
        payload["reasoning_effort"] = reasoning_effort

    meta["llm_called"] = True
    try:
        r = requests.post(
            endpoint,
            timeout=60,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json=payload,
        )
        if r.status_code == 429:
            return "⚠️ 目前 LLM API 達到頻率或額度限制（HTTP 429），請稍候約 1 分鐘後再試。", meta
        if r.status_code >= 400:
            return f"⚠️ API 請求失敗（HTTP {r.status_code}）：{r.text[:120]}", meta

        ans = r.json()["choices"][0]["message"]["content"].strip()
        if QA_REFUSAL_MSG in ans:
            meta["llm_refused"] = True
            return QA_REFUSAL_MSG, meta

        # 【後置核對】逐家驗證引用頁碼是否真的出現在該公司本次檢索到的片段中
        bad_citations = _verify_citations(ans, company_names, meta["valid_pages"])
        if bad_citations:
            meta["citation_warnings"] = bad_citations
            ans += (
                "\n\n> ⚠️ *頁碼核對提醒：回答中出現未在本次檢索片段內的頁碼（"
                + "；".join(bad_citations)
                + "），請展開下方原文核對。*"
            )
        return ans, meta
    except Exception as e:
        return f"⚠️ 連線發生錯誤：{type(e).__name__}: {str(e)[:120]}", meta


# ==============================================================================
# 8. 跨檢索模式比較與量化因子回測工具
# ==============================================================================

def compare_modes(db_df: pd.DataFrame, year: str, tickers: list):
    """當資料庫同時具備同年度同批金控的 TF-IDF 與向量評分時，計算分數差、MAD 與 Spearman 等級相關。"""
    sub = db_df[(db_df["年度"] == str(year)) & (db_df["代碼"].isin(tickers))]
    if sub.empty:
        return None
    modes = sub["檢索模式"].unique().tolist()
    tfidf_modes = [m for m in modes if "TF-IDF" in m]
    vec_modes = [m for m in modes if "向量" in m]
    if not tfidf_modes or not vec_modes:
        return None

    m_tf, m_vec = tfidf_modes[0], vec_modes[0]
    df_tf = sub[sub["檢索模式"] == m_tf].pivot_table(index="公司", columns="構面", values="分數", aggfunc="last")
    df_vec = sub[sub["檢索模式"] == m_vec].pivot_table(index="公司", columns="構面", values="分數", aggfunc="last")
    common_comps = df_tf.index.intersection(df_vec.index)
    if len(common_comps) < 2:
        return None

    df_tf = df_tf.loc[common_comps]
    df_vec = df_vec.loc[common_comps]
    diff_df = (df_vec - df_tf).round(2)
    mad_series = diff_df.abs().mean().round(2)

    avg_tf = df_tf.mean(axis=1)
    avg_vec = df_vec.mean(axis=1)
    rho, pval = spearmanr(avg_tf, avg_vec)
    summary_df = pd.DataFrame({
        "TF-IDF 平均分": avg_tf.round(2),
        "向量檢索平均分": avg_vec.round(2),
        "分數差 (向量 - TF-IDF)": (avg_vec - avg_tf).round(2),
        "TF-IDF 排名": avg_tf.rank(ascending=False, method="min").astype(int),
        "向量檢索排名": avg_vec.rank(ascending=False, method="min").astype(int),
    })
    return {
        "summary": summary_df,
        "diff_matrix": diff_df,
        "mad": mad_series,
        "rho": float(rho) if not math.isnan(rho) else 0.0,
        "pval": float(pval) if not math.isnan(pval) else 1.0,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def get_prices(tickers: tuple, start_dt: str, end_dt: str, finmind_token: str = "") -> pd.DataFrame:
    """優先從 yfinance 取得還原權息收盤價，失敗時切換 FinMind API 備援。"""
    px_dict = {}
    try:
        import yfinance as yf
        raw = yf.download(list(tickers), start=start_dt, end=end_dt, auto_adjust=True, progress=False)
        if not raw.empty:
            close_df = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
            if not isinstance(raw.columns, pd.MultiIndex) and len(tickers) == 1:
                close_df.columns = [tickers[0]]
            for t in tickers:
                if t in close_df.columns and close_df[t].dropna().shape[0] > 5:
                    px_dict[t] = close_df[t].dropna()
    except Exception:
        pass

    missing = [t for t in tickers if t not in px_dict]
    if missing:
        for t in missing:
            stock_id = t.replace(".TW", "")
            params = {
                "dataset": "TaiwanStockPrice",
                "data_id": stock_id,
                "start_date": start_dt,
                "end_date": end_dt,
            }
            if finmind_token:
                params["token"] = finmind_token
            try:
                r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=20)
                data = r.json().get("data", [])
                if data:
                    s = pd.Series(
                        {pd.to_datetime(d["date"]): float(d["close"]) for d in data if d.get("close")},
                        name=t,
                    )
                    if len(s) > 5:
                        px_dict[t] = s
            except Exception:
                pass

    if not px_dict:
        return pd.DataFrame()
    df = pd.DataFrame(px_dict).sort_index().ffill().dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def get_benchmark(start_dt: str, end_dt: str) -> pd.Series:
    """抓取臺灣金融保險類指數 (^TFNI)。"""
    try:
        import yfinance as yf
        raw = yf.download("^TFNI", start=start_dt, end=end_dt, auto_adjust=True, progress=False)
        if not raw.empty:
            s = raw["Close"].squeeze().dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None)
            s.name = "^TFNI 金融保險類指數"
            return s
    except Exception:
        pass
    return pd.Series(dtype=float)


def align_with_benchmark(px_df: pd.DataFrame, bench: pd.Series):
    if bench.empty:
        return px_df, pd.Series(dtype=float)
    common_idx = px_df.index.intersection(bench.index)
    return px_df.loc[common_idx], bench.loc[common_idx]


def metrics(nav: pd.Series, rf: float = 0.015) -> dict:
    rets = nav.pct_change().dropna()
    if len(rets) < 2:
        return {"CAGR": "0.00%", "年化波動率": "0.00%", "Sharpe Ratio": "0.00", "最大回撤 (MDD)": "0.00%", "95% 日 VaR": "0.00%"}
    n_days = len(rets)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (252.0 / n_days) - 1.0
    vol = rets.std() * np.sqrt(252.0)
    sharpe = (cagr - rf) / vol if vol > 0 else 0.0
    dd = nav / nav.cummax() - 1.0
    mdd = dd.min()
    var95 = np.percentile(rets, 5)
    return {
        "CAGR": f"{cagr:.2%}",
        "年化波動率": f"{vol:.2%}",
        "Sharpe Ratio": f"{sharpe:.2f}",
        "最大回撤 (MDD)": f"{mdd:.2%}",
        "95% 日 VaR": f"{var95:.2%}",
    }


# ==============================================================================
# 9. 側邊欄參數控制
# ==============================================================================

with st.sidebar:
    st.header("⚙️ 系統與模型設定")

    retrieval_mode = st.radio(
        "檢索軌道選擇",
        ["基礎模式（TF-IDF 字元檢索）", "向量檢索模式（Qdrant Cloud）"],
        index=0,
    )
    is_vec_mode = retrieval_mode.startswith("向量")

    if is_vec_mode:
        vec_top_k = st.slider("向量檢索 Top-K 段落數", 3, 15, 10)
        score_threshold = st.slider("語意相似度門檻（同步套用至評分與問答）", 0.30, 0.90, 0.65, 0.05)
        top_k, min_sim = 5, 0.0
    else:
        top_k = st.slider("TF-IDF Top-K 段落數", 3, 12, 5)
        min_sim = st.slider("最低字元相似度門檻（同步套用至評分與問答）", 0.0, 0.50, 0.0, 0.02)
        vec_top_k, score_threshold = 10, 0.65

    # 隱藏 Qdrant 與 LLM API 連線欄位（改由背景 st.secrets / 環境變數讀取）
    qdrant_url = _get_secret("QDRANT_URL")
    qdrant_key = _get_secret("QDRANT_API_KEY")
    qdrant_col = _get_secret("QDRANT_COLLECTION", "esg_report_chunks")
    embed_model_cfg = _get_secret("EMBED_MODEL")
    embed_api_url = _get_secret("EMBED_API_URL")
    embed_api_key = _get_secret("EMBED_API_KEY")
    embed_api_model = _get_secret("EMBED_API_MODEL")
    endpoint = _get_secret("LLM_ENDPOINT", "https://api.groq.com/openai/v1/chat/completions")
    token =  st.text_input("LLM_API_KEY", value=_get_secret("LLM_API_KEY"), type="password")
    model = _get_secret("LLM_MODEL", "llama-3.3-70b-versatile")
    LLM_REASONING_EFFORT = _get_secret("LLM_REASONING_EFFORT", "low")

    st.divider()
    llm_workers = st.slider("LLM 平行請求執行緒數", 1, 4, 2)
    reuse_db = st.checkbox("優先沿用 scores_db.csv 既有評分（省額度）", value=True)

    st.divider()
    st.subheader("📈 回測參數（步驟 4）")
    bt_start = st.date_input("回測起始日", value=date(2025, 1, 1))
    bt_end = st.date_input("回測結束日", value=date.today())
    rf_rate = st.number_input("無風險利率 (%)", value=1.5, step=0.1) / 100.0
    finmind_token = st.text_input("FinMind Token（選填備援）", value=_get_secret("FINMIND_TOKEN"), type="password")


# ==============================================================================
# 10. 主畫面與核心評分執行函式
# ==============================================================================

st.title("🌿 臺灣金融業永續報告書碳揭露評分與分析平台")
st.caption("離線向量化 × 雙軌混合 RAG 檢索 × 嚴格頁碼溯源評分 × 實績互動問答 × ESG 因子回測")


def run_scoring(tickers: list, year: str, mode: str) -> bool:
    texts_map = st.session_state.get("loaded_texts", {})
    db_df = load_scores_db()
    use_vec = mode.startswith("向量")

    base = {}
    progress = st.progress(0, text="正在執行 RAG 段落檢索與規則基準比對...")
    total_pairs = len(tickers) * len(RUBRIC)
    done = 0

    for t in tickers:
        comp = COMPANIES[t]
        full_txt = texts_map.get(t, "")
        chunks = split_paragraphs(full_txt) if full_txt else []
        vec_obj, mat_obj = (make_tfidf(chunks) if (not use_vec and chunks) else (None, None))

        for dim, cfg in RUBRIC.items():
            if use_vec:
                picked, v_err = vector_retrieve(
                    t, year, dim, qdrant_url, qdrant_key, qdrant_col,
                    top_k=vec_top_k, score_threshold=score_threshold,
                )
                if v_err:
                    st.warning(f"{comp} - {dim}：{v_err}")
            else:
                picked = retrieve_fast(chunks, vec_obj, mat_obj, cfg["query"], top_k=top_k, min_sim=min_sim) if chunks else []

            p_chunks = [p[0] for p in picked]
            top_sc = picked[0][1] if picked else 0.0
            r_sc, r_rsn, r_snip = rule_score(p_chunks, cfg["keywords"])
            base[(t, dim)] = (r_sc, r_rsn, r_snip, top_sc, p_chunks)
            done += 1
            progress.progress(done / max(1, total_pairs))

    llm_results = {}
    need_llm = []
    for t in tickers:
        for dim in RUBRIC:
            if reuse_db and not db_df.empty:
                hit = db_df[
                    (db_df["年度"] == str(year))
                    & (db_df["代碼"] == t)
                    & (db_df["檢索模式"] == mode)
                    & (db_df["模型"] == model)
                    & (db_df["構面"] == dim)
                ]
                if not hit.empty:
                    r0 = hit.iloc[-1]
                    llm_results[(t, dim)] = {
                        "score": float(r0["分數"]),
                        "reason": str(r0["說明"]),
                        "ev_type": str(r0["佐證類型"]),
                        "ev_text": str(r0["原文佐證"]),
                    }
                    continue

            p_chunks = base[(t, dim)][4]
            if not p_chunks:
                reason_empty = (
                    f"沒有段落達到相似度門檻（{score_threshold}）"
                    if use_vec else "無檢索到相關段落"
                )
                llm_results[(t, dim)] = {
                    "score": 0.0,
                    "reason": reason_empty,
                    "ev_type": "無檢索段落",
                    "ev_text": "",
                }
            elif token:
                need_llm.append((t, dim))

    if need_llm and token:
        progress.progress(0, text=f"正在呼叫 LLM 進行嚴格佐證評分（共 {len(need_llm)} 項）...")
        failed_items = []
        quota_exhausted = False

        with ThreadPoolExecutor(max_workers=llm_workers) as ex:
            fut_map = {
                ex.submit(
                    llm_review, COMPANIES[t], dim, base[(t, dim)][4],
                    endpoint, token, model, LLM_REASONING_EFFORT
                ): (t, dim)
                for (t, dim) in need_llm
            }
            for idx, fut in enumerate(as_completed(fut_map), start=1):
                t, dim = fut_map[fut]
                res_obj, err_msg = fut.result()
                if res_obj is not None:
                    llm_results[(t, dim)] = res_obj
                else:
                    if err_msg == "DAILY_QUOTA_EXCEEDED":
                        quota_exhausted = True
                    failed_items.append((t, dim, err_msg))
                progress.progress(idx / len(need_llm))

        if failed_items and not quota_exhausted:
            time.sleep(2.0)
            for t, dim, _ in failed_items:
                res_obj, err_msg = llm_review(
                    COMPANIES[t], dim, base[(t, dim)][4],
                    endpoint, token, model, LLM_REASONING_EFFORT, max_retries=2
                )
                if res_obj is not None:
                    llm_results[(t, dim)] = res_obj

    progress.empty()

    rows = []
    evidence = []
    new_db_records = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for t in tickers:
        comp = COMPANIES[t]
        row_dict = {"年度": str(year), "代碼": t, "公司": comp}
        dim_scores = []

        for dim in RUBRIC:
            r_sc, r_rsn, r_snip, _, p_chunks = base[(t, dim)]
            item = llm_results.get((t, dim))

            if item and "ev_type" in item:
                final_sc = item["score"]
                final_rsn = item["reason"]
                ev_type = item["ev_type"]
                ev_txt = item["ev_text"]
            elif item and "score" in item:
                final_sc = item["score"]
                final_rsn = item["reason"]
                pages = item.get("pages", [])
                cited_blocks = []
                for pno in pages:
                    for ch in p_chunks:
                        if ch.startswith(f"[p{pno}]"):
                            cited_blocks.append(ch[:300])
                if cited_blocks:
                    ev_type = "LLM 引用"
                    ev_txt = "\n---\n".join(dict.fromkeys(cited_blocks))
                else:
                    ev_type = "檢索片段" if p_chunks else "無佐證"
                    ev_txt = "\n---\n".join(c[:300] for c in p_chunks[:2])
            else:
                final_sc = r_sc
                final_rsn = f"⚠️ {r_rsn}（LLM 未回應，已採規則保底計分）"
                ev_type = "規則保底 ⚠️"
                ev_txt = r_snip

            row_dict[dim] = round(final_sc, 2)
            dim_scores.append(final_sc)
            evidence.append({
                "年度": str(year),
                "代碼": t,
                "公司": comp,
                "構面": dim,
                "分數": round(final_sc, 2),
                "說明": final_rsn,
                "佐證類型": ev_type,
                "原文佐證": ev_txt,
            })
            new_db_records.append({
                "年度": str(year),
                "代碼": t,
                "公司": comp,
                "檢索模式": mode,
                "模型": model,
                "構面": dim,
                "分數": round(final_sc, 2),
                "說明": final_rsn,
                "佐證類型": ev_type,
                "原文佐證": ev_txt,
                "更新時間": now_str,
            })

        row_dict["總分(平均)"] = round(float(np.mean(dim_scores)), 2)
        rows.append(row_dict)

    score_df = pd.DataFrame(rows)
    score_df["排名"] = score_df["總分(平均)"].rank(ascending=False, method="min").astype(int)
    score_df = score_df.sort_values(["排名", "代碼"]).reset_index(drop=True)
    ordered_cols = [c for c in SCORE_TABLE_COLUMNS if c in score_df.columns] + [
        c for c in score_df.columns if c not in SCORE_TABLE_COLUMNS
    ]
    score_df = score_df[ordered_cols]

    if new_db_records:
        save_scores_db(new_db_records)

    st.session_state["scores"] = score_df
    st.session_state["evidence"] = pd.DataFrame(evidence)
    st.session_state["scored_mode"] = mode
    st.session_state["scored_tickers"] = list(tickers)
    st.session_state["lib_year"] = str(year)
    st.session_state["full_evidence"] = {
        (COMPANIES[t], dim): base[(t, dim)][4]
        for t in tickers for dim in RUBRIC if base[(t, dim)][4]
    }
    return True


# ==============================================================================
# 11. 五大功能分頁
# ==============================================================================

t1, t2, t3, t4, t5 = st.tabs([
    "📂 1 取得報告書",
    "🤖 2 RAG 評分",
    "📊 3 差異比較",
    "📈 4 因子回測",
    "💬 5 報告書實績問答",
])

# ---------------- Tab 1：取得報告書 ----------------
with t1:
    st.subheader("📂 步驟 1：載入已評分資料庫或取得永續報告書 PDF")

    db_df = load_scores_db()
    if not db_df.empty:
        with st.expander("⚡ 快速通道：直接載入 scores_db.csv 歷史評分結果（免重跑 LLM）", expanded=True):
            c_y, c_m, c_mod = st.columns(3)
            avail_years = sorted(db_df["年度"].unique().tolist(), reverse=True)
            sel_db_year = c_y.selectbox("資料庫年度", avail_years, key="db_year_sel")
            sub_y = db_df[db_df["年度"] == sel_db_year]
            sel_db_mode = c_m.selectbox("檢索模式", sub_y["檢索模式"].unique().tolist(), key="db_mode_sel")
            sub_m = sub_y[sub_y["檢索模式"] == sel_db_mode]
            sel_db_model = c_mod.selectbox("評分模型", sub_m["模型"].unique().tolist(), key="db_model_sel")

            if st.button("📥 載入此組歷史評分至分析平台", type="primary"):
                target_sub = sub_m[sub_m["模型"] == sel_db_model]
                rows = []
                for t_code, grp in target_sub.groupby("代碼"):
                    comp = COMPANIES.get(t_code, grp["公司"].iloc[0])
                    r_dict = {"年度": sel_db_year, "代碼": t_code, "公司": comp}
                    vals = []
                    for d in RUBRIC:
                        d_row = grp[grp["構面"] == d]
                        sc = float(d_row["分數"].iloc[-1]) if not d_row.empty else 0.0
                        r_dict[d] = sc
                        vals.append(sc)
                    r_dict["總分(平均)"] = round(float(np.mean(vals)), 2)
                    rows.append(r_dict)
                s_df = pd.DataFrame(rows)
                s_df["排名"] = s_df["總分(平均)"].rank(ascending=False, method="min").astype(int)
                s_df = s_df.sort_values(["排名", "代碼"]).reset_index(drop=True)
                ordered_cols = [c for c in SCORE_TABLE_COLUMNS if c in s_df.columns] + [
                    c for c in s_df.columns if c not in SCORE_TABLE_COLUMNS
                ]
                s_df = s_df[ordered_cols]

                st.session_state["scores"] = s_df
                st.session_state["evidence"] = target_sub[
                    ["年度", "代碼", "公司", "構面", "分數", "說明", "佐證類型", "原文佐證"]
                ].copy()
                st.session_state["scored_mode"] = "db"
                st.session_state["scored_tickers"] = s_df["代碼"].tolist()
                st.session_state["lib_year"] = sel_db_year
                st.success(f"已載入 {sel_db_year} 年度共 {len(s_df)} 家金控的歷史評分！可直接前往「步驟 3、4、5」分析。")

    st.divider()

    st.markdown("### 📚 方法 A：從預設資料庫（`reports_index.csv` / `reports/`）批次載入")
    lib_df = load_library()
    default_year = "2024"
    if not lib_df.empty and lib_df["year"].str.strip().any():
        valid_years = sorted([y for y in lib_df["year"].unique() if y], reverse=True)
        sel_year = st.selectbox("選擇報告書年度", valid_years, key="lib_year_box")
    else:
        sel_year = st.text_input("輸入報告書年度（西元）", value=default_year)

    ticker_options = [f"{t} {name}" for t, name in COMPANIES.items()]
    picked_labels = st.multiselect("勾選要分析的金控公司", ticker_options, default=ticker_options[:4])
    picked_tickers = [lbl.split()[0] for lbl in picked_labels]

    if st.button("🚀 載入所選金控報告書", use_container_width=True):
        if not picked_tickers:
            st.warning("請至少勾選一家金控。")
        elif is_vec_mode:
            st.session_state["ready_tickers"] = picked_tickers
            st.session_state["lib_year"] = sel_year
            st.session_state["loaded_texts"] = {}
            st.success(f"已鎖定 {sel_year} 年度共 {len(picked_tickers)} 家金控（向量檢索模式將直接查詢 Qdrant Cloud）。")
        else:
            tasks = []
            for t in picked_tickers:
                match = lib_df[(lib_df["ticker"] == t) & (lib_df["year"] == str(sel_year))] if not lib_df.empty else pd.DataFrame()
                u = match["url"].iloc[0] if not match.empty else ""
                lp = match["local_path"].iloc[0] if not match.empty else ""
                tasks.append((t, sel_year, u, lp))

            with st.spinner("正在平行下載並解析 PDF 報告書..."):
                res_map = load_texts_parallel(tasks, workers=3)

            loaded = st.session_state.setdefault("loaded_texts", {})
            ready = []
            for (t, y), (txt, pages, err) in res_map.items():
                if txt:
                    loaded[t] = txt
                    ready.append(t)
                    st.write(f"✅ **{COMPANIES[t]} ({t})**：成功載入（共 {pages} 頁，{len(txt):,} 字）")
                else:
                    st.error(f"❌ **{COMPANIES[t]} ({t})**：載入失敗（{err}）")
            st.session_state["ready_tickers"] = ready
            st.session_state["lib_year"] = sel_year

    st.divider()

    c_crawl, c_up = st.columns(2)
    with c_crawl:
        st.markdown("### 🌐 方法 B：官網即時爬蟲／搜尋備援")
        crawl_lbl = st.selectbox("選擇目標金控", ticker_options, key="crawl_sel")
        crawl_t = crawl_lbl.split()[0]
        if st.button("🔍 搜尋該金控官網永續報告書"):
            with st.spinner(f"正在爬取 {COMPANIES[crawl_t]} 永續網站..."):
                found = crawl_report_page(OFFICIAL_ESG_URLS.get(crawl_t, ""), sel_year)
                if not found:
                    dom = urlparse(OFFICIAL_ESG_URLS.get(crawl_t, "")).netloc
                    found = search_reports(COMPANIES[crawl_t], sel_year, dom)
                st.session_state["crawl_results"] = (crawl_t, found)

        if "crawl_results" in st.session_state and st.session_state["crawl_results"][0] == crawl_t:
            links = st.session_state["crawl_results"][1]
            if not links:
                st.info("未自動找到 PDF 連結，建議改用右側手動上傳。")
            else:
                for idx, lk in enumerate(links):
                    st.markdown(f"- [{lk['title']}]({lk['url']})")
                    if st.button(f"下載並載入此檔 #{idx+1}", key=f"dl_{crawl_t}_{idx}"):
                        txt, pages, err = get_report_text(crawl_t, sel_year, url=lk["url"])
                        if txt:
                            st.session_state.setdefault("loaded_texts", {})[crawl_t] = txt
                            rt = st.session_state.setdefault("ready_tickers", [])
                            if crawl_t not in rt:
                                rt.append(crawl_t)
                            st.session_state["lib_year"] = sel_year
                            st.success(f"已載入 {COMPANIES[crawl_t]}（{pages} 頁）！")
                        else:
                            st.error(f"載入失敗：{err}")

    with c_up:
        st.markdown("### 📤 方法 C：手動上傳 PDF 報告書")
        up_lbl = st.selectbox("對應金控", ticker_options, key="up_sel")
        up_t = up_lbl.split()[0]
        up_file = st.file_uploader("選擇 PDF 檔案", type=["pdf"], key="pdf_uploader")
        if up_file is not None and st.button("📥 解析上傳的 PDF"):
            txt, pages, err = get_report_text(up_t, sel_year, raw_bytes=up_file.read())
            if txt:
                st.session_state.setdefault("loaded_texts", {})[up_t] = txt
                rt = st.session_state.setdefault("ready_tickers", [])
                if up_t not in rt:
                    rt.append(up_t)
                st.session_state["lib_year"] = sel_year
                st.success(f"已解析 {COMPANIES[up_t]} 上傳檔案（共 {pages} 頁）！")
            else:
                st.error(f"解析失敗：{err}")


# ---------------- Tab 2：RAG 評分 ----------------
with t2:
    st.subheader("🤖 步驟 2：執行六大構面 RAG 檢索與 LLM 佐證評分")
    ready_list = st.session_state.get("ready_tickers", [])
    cur_year = st.session_state.get("lib_year", "2024")

    if not ready_list and "scores" not in st.session_state:
        st.info("請先在「步驟 1」載入至少一家金控的永續報告書（或載入歷史資料庫）。")
    else:
        if ready_list:
            st.write(f"目前已就緒金控（**{cur_year} 年度**）：" + "、".join(COMPANIES[t] for t in ready_list))
            if not token:
                st.warning("尚未填入 LLM API Key，執行時將自動採用「關鍵詞規則基準（rule_score）」計分。")

            if st.button("⚡ 開始執行 RAG 評分", type="primary"):
                run_scoring(ready_list, cur_year, retrieval_mode)
                st.success("評分完成！結果已同步寫入 scores_db.csv。")

        if "scores" in st.session_state:
            sc_df = st.session_state["scores"]
            ev_df = st.session_state["evidence"]

            st.markdown("### 📋 評分總表")
            ordered_cols = [c for c in SCORE_TABLE_COLUMNS if c in sc_df.columns] + [
                c for c in sc_df.columns if c not in SCORE_TABLE_COLUMNS
            ]
            sc_df_display = sc_df[ordered_cols]
            st.dataframe(sc_df_display, use_container_width=True, hide_index=True)

            if os.path.exists(SCORES_DB_PATH):
                with open(SCORES_DB_PATH, "rb") as f:
                    st.download_button(
                        "💾 下載最新 scores_db.csv（可覆蓋回 GitHub 永久保存）",
                        data=f.read(),
                        file_name="scores_db.csv",
                        mime="text/csv",
                    )

            with st.expander("🔍 原文佐證明細（點擊展開核對每構面 [pN] 頁碼與原文片段）"):
                filter_comp = st.selectbox("篩選金控", ["全部"] + sc_df["公司"].tolist(), key="ev_comp_filter")
                show_ev = ev_df if filter_comp == "全部" else ev_df[ev_df["公司"] == filter_comp]
                st.dataframe(show_ev, use_container_width=True, hide_index=True)


# ---------------- Tab 3：差異比較 ----------------
with t3:
    st.subheader("📊 步驟 3：跨金控多構面比較與檢索方法學驗證")
    if "scores" not in st.session_state:
        st.info("請先完成「步驟 1」或「步驟 2」取得評分資料。")
    else:
        sc_df = st.session_state["scores"]
        dims = list(RUBRIC.keys())

        c1, c2 = st.columns(2)
        with c1:
            fig_bar = px.bar(
                sc_df.sort_values("總分(平均)", ascending=True),
                x="總分(平均)",
                y="公司",
                orientation="h",
                text="總分(平均)",
                title="各金控永續碳揭露總平均得分（滿分 5 分）",
                color="總分(平均)",
                color_continuous_scale="Tealgrn",
            )
            fig_bar.update_layout(xaxis_range=[0, 5.3], showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)

        with c2:
            fig_radar = go.Figure()
            for _, r in sc_df.iterrows():
                vals = [r[d] for d in dims]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=dims + [dims[0]],
                        fill="toself",
                        name=r["公司"],
                        opacity=0.65,
                    )
                )
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
                title="六大永續構面雷達圖",
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        heat_data = sc_df.set_index("公司")[dims]
        fig_heat = px.imshow(
            heat_data,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="YlGnBu",
            zmin=0,
            zmax=5,
            title="金控 × 六大構面評分熱力圖",
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        st.divider()
        st.markdown("### 🔬 檢索方法學對比（TF-IDF vs. 向量檢索）")
        cmp_res = compare_modes(
            load_scores_db(),
            st.session_state.get("lib_year", "2024"),
            st.session_state.get("scored_tickers", []),
        )
        if cmp_res is None:
            st.caption("提示：若同年度、同批金控同時在 `scores_db.csv` 中具備「基礎模式（TF-IDF）」與「向量檢索模式」完整評分，此處將自動顯示兩者分數差、MAD 與 Spearman 等級相關係數。")
        else:
            m1, m2 = st.columns(2)
            m1.metric("Spearman 排名相關係數 (ρ)", f"{cmp_res['rho']:.3f}", f"p-value = {cmp_res['pval']:.4f}")
            m2.metric("整體平均絕對差 (MAD)", f"{cmp_res['mad'].mean():.2f} 分")
            st.dataframe(cmp_res["summary"], use_container_width=True)
            st.write("**各構面平均絕對差（MAD）：**", cmp_res["mad"].to_dict())


# ---------------- Tab 4：因子回測 ----------------
with t4:
    st.subheader("📈 步驟 4：ESG 碳揭露評分加權投資組合量化回測")
    if "scores" not in st.session_state:
        st.info("請先完成「步驟 1」或「步驟 2」取得評分權重。")
    else:
        sc_df = st.session_state["scores"]
        valid_sc = sc_df[sc_df["總分(平均)"] > 0].copy()
        if len(valid_sc) < 2:
            st.warning("至少需要 2 家總分大於 0 的金控才能建構投資組合回測。")
        elif st.button("📊 執行量化因子回測", type="primary"):
            tickers_bt = tuple(valid_sc["代碼"].tolist())
            scores_vec = valid_sc.set_index("代碼")["總分(平均)"]

            with st.spinner("正在下載還原權息股價與 ^TFNI 金融保險類指數..."):
                px_df = get_prices(tickers_bt, str(bt_start), str(bt_end), finmind_token)
                bench_s = get_benchmark(str(bt_start), str(bt_end))

            if px_df.empty or len(px_df) < 10:
                st.error("無法取得足夠的歷史股價資料，請檢查日期區間或網路連線。")
            else:
                px_aligned, bench_aligned = align_with_benchmark(px_df, bench_s)
                avail_t = px_aligned.columns.tolist()
                w_score = scores_vec.loc[avail_t]
                w_score = w_score / w_score.sum()
                w_equal = pd.Series(1.0 / len(avail_t), index=avail_t)

                rets_df = px_aligned.pct_change().fillna(0.0)
                nav_score = (1.0 + (rets_df * w_score).sum(axis=1)).cumprod()
                nav_equal = (1.0 + (rets_df * w_equal).sum(axis=1)).cumprod()

                nav_plot = pd.DataFrame({
                    "碳揭露評分加權組合": nav_score,
                    "等權重基準組合": nav_equal,
                })
                perf_rows = [
                    {"投資組合": "碳揭露評分加權組合", **metrics(nav_score, rf_rate)},
                    {"投資組合": "等權重基準組合", **metrics(nav_equal, rf_rate)},
                ]

                if not bench_aligned.empty:
                    nav_bench = bench_aligned / bench_aligned.iloc[0]
                    nav_plot["^TFNI 金融保險類指數"] = nav_bench
                    perf_rows.append({"投資組合": "^TFNI 金融保險類指數", **metrics(nav_bench, rf_rate)})

                st.markdown("### 🏆 投資組合績效與風險指標")
                st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)

                fig_nav = px.line(nav_plot, title="累積淨值走勢對比（起始日 = 1.0）")
                st.plotly_chart(fig_nav, use_container_width=True)

                dd_plot = nav_plot / nav_plot.cummax() - 1.0
                fig_dd = px.area(dd_plot, title="水下回撤圖（Underwater Drawdown）")
                st.plotly_chart(fig_dd, use_container_width=True)


# ---------------- Tab 5：報告書實績問答（即時重檢索 + 單選／多選雙模式） ----------------
def _render_qa_meta_expander(meta: dict):
    """在每則 AI 回覆下方呈現本次即時檢索到的片段、頁碼與相似度分數。"""
    if not meta:
        return
    mode_lbl = meta.get("mode", "")
    thr = meta.get("threshold", 0.0)
    hits = meta.get("total_hits", 0)
    blocked = meta.get("blocked", False)
    status_str = "已於檢索層攔截（未呼叫 LLM）" if blocked else f"共命中 {hits} 段（門檻 {thr:.2f}）"
    with st.expander(f"🔎 檢視本次即時檢索結果：{mode_lbl} ｜ {status_str}"):
        st.caption(f"檢索問句：`{meta.get('search_query', '')}`")
        if meta.get("fatal_error"):
            st.error(meta["fatal_error"])
        for comp, items in meta.get("retrieved", {}).items():
            ms = meta.get("max_scores", {}).get(comp)
            ms_txt = f"{ms:.3f}" if ms is not None else "無"
            if comp in meta.get("errors", {}):
                st.markdown(f"**【{comp}】** 查詢錯誤：{meta['errors'][comp]}")
            elif not items:
                st.markdown(f"**【{comp}】** 0 段達標（最高相似度：`{ms_txt}`，門檻：`{thr:.2f}`）")
            else:
                st.markdown(f"**【{comp}】** 命中 **{len(items)}** 段（最高相似度：`{ms_txt}`，門檻：`{thr:.2f}`）")
                for ch, sc in items:
                    st.text(f"[相似度 {sc:.3f}] {ch}")


with t5:
    st.subheader("💬 報告書原文實績問答（每次提問即時檢索 ＋ 門檻攔截）")
    st.caption("每次提問都會重新檢索報告書原文並檢查相似度門檻：未達門檻將直接攔截、不會交給 LLM；達標才將本次原文片段送給 LLM 作答並核對頁碼。")

    has_scores = "scores" in st.session_state
    ready_tickers = st.session_state.get("ready_tickers", [])

    if not has_scores and not ready_tickers:
        st.info("請先在「步驟 1」載入已評分資料庫，或選取並載入至少一家金控的永續報告書。")
    elif not token:
        st.error("尚未設定 LLM API Key，無法啟用互動問答功能。")
    else:
        if has_scores:
            sc_df = st.session_state["scores"]
            avail_companies = sc_df["公司"].tolist()
            qa_year = st.session_state.get("lib_year", sc_df["年度"].iloc[0] if "年度" in sc_df.columns else "2024")
        else:
            sc_df = pd.DataFrame()
            avail_companies = [COMPANIES[t] for t in ready_tickers if t in COMPANIES]
            qa_year = st.session_state.get("lib_year", "2024")

        qa_tfidf_min_sim = max(float(min_sim), 0.06) if not is_vec_mode else float(min_sim)
        if is_vec_mode:
            st.info(
                f"📡 **目前即時檢索軌道：Qdrant 向量檢索**（每次提問重新向量化並重查 Qdrant）｜ "
                f"年度：`{qa_year}` ｜ Top-K：`{vec_top_k}` ｜ 門檻 `score_threshold`：**`{score_threshold:.2f}`**"
            )
            if not qdrant_url or not qdrant_key:
                st.warning("尚未偵測到 `QDRANT_URL` / `QDRANT_API_KEY`，送出問題時將自動攔截（不會繞過檢索交給 LLM）。")
        else:
            note_extra = "（側邊欄原設 0.00，問答自動保底 0.06 以過濾無關問題）" if float(min_sim) < 0.06 else ""
            st.info(
                f"📄 **目前即時檢索軌道：TF-IDF 整本 PDF 全文檢索** ｜ "
                f"年度：`{qa_year}` ｜ Top-K：`{top_k}` ｜ 門檻 `min_sim`：**`{qa_tfidf_min_sim:.2f}`** {note_extra}"
            )

        qa_mode = st.radio(
            "選擇分析模式",
            ["🔍 單家深度剖析（單選）", "⚖️ 多家跨行對比（多選）"],
            horizontal=True,
            key="qa_mode_radio",
        )
        is_multi_mode = qa_mode.startswith("⚖️")

        col_c, col_d = st.columns([1.2, 1.8])
        if is_multi_mode:
            default_picks = avail_companies[:2] if len(avail_companies) >= 2 else avail_companies
            selected_companies = col_c.multiselect(
                "選擇要對比的金控（建議 2–4 家）",
                avail_companies,
                default=default_picks,
                key="qa_company_multi",
            )
        else:
            sel_one = col_c.selectbox("選擇要深入了解的金控", avail_companies, key="qa_company_single")
            selected_companies = [sel_one] if sel_one else []

        sel_dims = col_d.multiselect(
            "上方分數摘要顯示構面（問答將即時檢索整本報告書，不限於 6 構面）",
            list(RUBRIC.keys()),
            default=list(RUBRIC.keys()),
            key="qa_dims_sel",
        )

        if is_multi_mode and len(selected_companies) < 2:
            st.warning("請至少選擇 **2 家金控**才能進行跨行對比（若目前僅載入 1 家，請先回「步驟 1」載入更多公司）。")
        elif not selected_companies:
            st.warning("請確認已選擇至少一家金控。")
        else:
            if is_multi_mode and len(selected_companies) > 4:
                st.caption("⚠️ 提醒：同時對比超過 4 家金控會送出較多文字，若遇到 API Token 限制，建議減少選取家數或調低 Top-K。")

            if has_scores and sel_dims:
                sub_sc = sc_df[sc_df["公司"].isin(selected_companies)].set_index("公司").reindex(selected_companies)
                for comp_name, comp_row in sub_sc.iterrows():
                    st.caption(
                        f"📌 **{comp_name}（{qa_year} 年）** 總平均：**{comp_row['總分(平均)']} / 5 分** ｜ "
                        + " ｜ ".join(f"{d}：{comp_row[d]}分" for d in sel_dims if d in comp_row)
                    )

            qa_store = st.session_state.setdefault("qa_histories", {})
            mode_tag = "cmp" if is_multi_mode else "single"
            chat_key = f"{qa_year}_{mode_tag}_{'_'.join(sorted(selected_companies))}"
            history = qa_store.setdefault(chat_key, [])

            st.markdown("**⚡ 一鍵快速提問（同樣執行即時檢索）：**")
            b1, b2, b3, b4 = st.columns([2.2, 2.2, 2.2, 1])
            preset_q = None
            preset_search_q = None
            target_str = "、".join(selected_companies)

            if is_multi_mode:
                if b1.button("⚖️ 實績大比拼：各家真正做到的差異？", use_container_width=True):
                    preset_q = f"請根據{target_str}本次檢索到的報告書原文，橫向對比他們「真正已經落實的具體制度與行動」有什麼差異？請用表格搭配重點說明並標註公司與頁碼。"
                    preset_search_q = "PCAF 方法學 範疇三 投融資碳排 減碳目標 第三方確信 高碳排 撤資 制度"
                if b2.button("🏆 領先與落後：誰的數據與查證最完整？", use_container_width=True):
                    preset_q = f"請比較{target_str}的揭露深度：哪幾家有提出具體數據、方法學與第三方查證？哪幾家目前還停留在原則性宣示或證據不足？"
                    preset_search_q = "第三方確信 有限確信 合理確信 ISAE 3000 ISO 14064 資料品質分數 PCAF"
                if b3.button("📊 量化指標橫向對照（碳排／覆蓋率／目標）", use_container_width=True):
                    preset_q = f"請把{target_str}在原文片段中提到的所有量化數據（例如範疇三碳排 tCO2e、盤查覆蓋率 %、減碳目標年份）整理成跨公司對照表。"
                    preset_search_q = "投融資碳排放量 tCO2e 盤查覆蓋率 % SBTi 2030 2050 淨零目標"
            else:
                comp_single = selected_companies[0]
                if b1.button("📋 全面盤點：真正做到了哪些事？", use_container_width=True):
                    preset_q = f"請根據{comp_single}本次檢索到的報告書原文，重點整理他們「真正已經做到、有具體制度或數據支撐」的減碳與永續作為？並標註頁碼。"
                    preset_search_q = "永續發展 減碳措施 PCAF 投融資碳排 減碳目標 議合 轉型金融"
                if b2.button("⚠️ 揭露缺口：哪些還停留在口號？", use_container_width=True):
                    preset_q = f"請幫我檢視{comp_single}本次檢索到的原文片段中，有哪些部分目前只停留在願景口號、或缺乏具體數據與查證？"
                    preset_search_q = "淨零目標 減碳願景 第三方確信 有限確信 範疇三 盤查覆蓋率"
                if b3.button("📊 數據萃取：列出所有碳排與覆蓋率數字", use_container_width=True):
                    preset_q = f"請從{comp_single}本次檢索到的原文片段中，精準萃取出所有與碳排放量（tCO2e）、盤查覆蓋率（%）、減碳目標年份或金額相關的量化數字。"
                    preset_search_q = "投融資碳排放量 tCO2e 盤查覆蓋率 % 溫室氣體排放 減碳目標 2030 2050"

            if b4.button("🗑️ 清除對話", use_container_width=True):
                qa_store[chat_key] = []
                st.rerun()

            for msg in history:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg["role"] == "assistant" and msg.get("meta"):
                        _render_qa_meta_expander(msg["meta"])

            placeholder = (
                f"針對「{target_str}」的永續報告書提問…（例如：哪一家在煤炭撤資或高碳排授信限制最嚴格？）"
                if is_multi_mode else
                f"針對「{selected_companies[0]}」的永續報告書提問…（例如：玉山金有哪些減碳措施？）"
            )
            user_q = st.chat_input(placeholder)
            display_q = preset_q or user_q
            search_q = preset_search_q or user_q

            if display_q:
                with st.chat_message("user"):
                    st.markdown(display_q)

                with st.chat_message("assistant"):
                    spinner_lbl = (
                        f"正在將問題向量化、搜尋 Qdrant 並驗證相似度門檻（{score_threshold:.2f}）…"
                        if is_vec_mode else
                        f"正在重新檢索 {target_str} 的報告書全文並驗證相似度門檻（{qa_tfidf_min_sim:.2f}）…"
                    )
                    with st.spinner(spinner_lbl):
                        ans, qa_meta = ask_company_qa(
                            selected_companies,
                            qa_year,
                            sel_dims,
                            history,
                            display_q,
                            endpoint,
                            token,
                            model,
                            LLM_REASONING_EFFORT,
                            search_query=search_q,
                            use_vec=is_vec_mode,
                            qdrant_url=qdrant_url,
                            qdrant_key=qdrant_key,
                            qdrant_col=qdrant_col,
                            vec_top_k=vec_top_k,
                            score_threshold=score_threshold,
                            tfidf_top_k=top_k,
                            tfidf_min_sim=qa_tfidf_min_sim,
                            embed_model=embed_model_cfg,
                            embed_api_url=embed_api_url,
                            embed_api_key=embed_api_key,
                            embed_api_model=embed_api_model,
                        )
                    st.markdown(ans)
                    _render_qa_meta_expander(qa_meta)

                history.append({"role": "user", "content": display_q, "meta": {"blocked": qa_meta.get("blocked", False), "llm_refused": qa_meta.get("llm_refused", False)}})
                history.append({"role": "assistant", "content": ans, "meta": qa_meta})

st.divider()
st.caption("資料來源：各金控公開永續報告書、Qdrant Cloud 向量資料庫、Yahoo Finance (`yfinance`) 與 FinMind。")
