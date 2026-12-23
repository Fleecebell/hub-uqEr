"""Find and download source annual reports for the online workbench."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests

from tools.download_corpus import CNINFO_BASE, HEADERS, find_report, resolve_org
from tools.web_search import search_web

COMPANIES = {
    "688475": "萤石网络", "002415": "海康威视", "002368": "太极股份",
    "600562": "国睿科技", "600990": "四创电子",
}
PDF_HOSTS = {"www.cninfo.com.cn", "static.cninfo.com.cn", "www.sse.com.cn",
             "static.sse.com.cn", "www.szse.cn", "disc.static.szse.cn", "www.bse.cn"}
MAX_PDF_BYTES = 100 * 1024 * 1024


def official_pdf(url: str) -> str:
    parts = urlsplit(url)
    if (parts.scheme not in ("http", "https") or parts.netloc.lower() not in PDF_HOSTS
            or not parts.path.lower().endswith(".pdf")):
        raise ValueError("年报 PDF 链接不在已支持的官方披露站点。")
    return urlunsplit(("https", parts.netloc.lower(), parts.path, parts.query, ""))


def discover_reports(codes: list[str], years: list[str]) -> tuple[list[dict], list[dict]]:
    def find_company(code: str) -> tuple[list[dict], list[dict]]:
        org = resolve_org(code)
        company = org[1] if org else COMPANIES.get(code, code)
        reports, missing = [], []
        for year in years:
            try:
                item = find_report(code, org[0], year) if org else None
                if item:
                    reports.append({
                        "stock_code": code, "company_name": company, "year": year,
                        "title": re.sub(r"<[^>]+>", "", item["announcementTitle"]),
                        "source_url": official_pdf(urljoin(CNINFO_BASE, item["adjunctUrl"])),
                        "announcement_id": item.get("announcementId"),
                        "published_at": item.get("announcementTime"),
                        "discovery": "cninfo",
                    })
                    continue
                links = search_web(f"{company} {code} {year}年年度报告 PDF", limit=5,
                                   domains=tuple(sorted(PDF_HOSTS)))
                for row in links:
                    title = re.sub(r"\s+", "", row["title"])
                    if (not re.search(rf"{year}年?年度报告", title)
                            or any(s in title for s in ("摘要", "英文", "更正公告", "取消"))
                            or (company not in title and code not in title)):
                        continue
                    try:
                        url = official_pdf(row["url"])
                    except ValueError:
                        continue
                    reports.append({
                        "stock_code": code, "company_name": company, "year": year,
                        "title": row["title"], "source_url": url, "announcement_id": None,
                        "published_at": row["published_at"], "discovery": "web",
                    })
                    break
                else:
                    missing.append({"stock_code": code, "year": year, "reason": "未找到可核验的正式年报 PDF"})
            except (RuntimeError, ValueError) as exc:
                missing.append({"stock_code": code, "year": year, "reason": str(exc)})
        return reports, missing

    reports, missing = [], []
    with ThreadPoolExecutor(max_workers=min(4, len(codes))) as workers:
        for found, absent in workers.map(find_company, codes):
            reports.extend(found)
            missing.extend(absent)
    return reports, missing


def download_pdf(url: str, path: Path) -> None:
    """Fetch a bounded PDF, checking the host before following each redirect."""
    url = official_pdf(url)
    for _ in range(4):
        with requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]},
                          stream=True, timeout=(10, 90), allow_redirects=False) as response:
            if response.is_redirect:
                url = official_pdf(urljoin(url, response.headers["Location"]))
                continue
            response.raise_for_status()
            parts = response.iter_content(65536)
            first = next(parts, b"")
            if b"%PDF-" not in first[:1024]:
                raise ValueError("披露站点返回的文件不是 PDF。")
            size = len(first)
            with path.open("wb") as output:
                output.write(first)
                for part in parts:
                    size += len(part)
                    if size > MAX_PDF_BYTES:
                        raise ValueError("年报超过 100 MiB 下载上限。")
                    output.write(part)
            return
    raise ValueError("官方 PDF 重定向次数过多。")
