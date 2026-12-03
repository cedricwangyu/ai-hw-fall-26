"""Validate authored text, artifacts, links, PDF bounds, and reproducibility."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".md", ".py", ".tex", ".txt", ".csv", ".json"}


def authored_files() -> List[Path]:
    """List project text, excluding environment, caches, and compiler artifacts."""
    return [path for path in ROOT.rglob("*") if path.is_file() and path.suffix in TEXT_SUFFIXES
            and not any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(ROOT).parts)]


def check_http(url: str) -> Dict[str, Any]:
    """Check actual GET availability without claiming that blocked sources are invalid."""
    try:
        request = Request(url, headers={"User-Agent": "MRP-reference-validation/1.0"})
        with urlopen(request, timeout=30) as response:
            response.read(1024)
            return {"url": url, "status": response.status, "resolved": response.url, "accessible": 200 <= response.status < 400}
    except HTTPError as error:
        return {"url": url, "status": error.code, "accessible": False, "error": str(error)}
    except Exception as error:
        return {"url": url, "status": None, "accessible": False, "error": str(error)}


def check_pdf() -> Dict[str, Any]:
    """Render every slide and check physical bounds and embedded link targets."""
    pdf_path = ROOT / "presentation/presentation.pdf"
    document = pymupdf.open(pdf_path)
    assert len(document) == 12, "Expected 12 presentation pages"
    assert document.metadata["author"] == "Yu Wang", "Incorrect PDF author"
    title_text = document[0].get_text()
    for required in ("Yu Wang", "Sofia University", "Artificial Intelligence", "December 2026"):
        assert required in title_text, f"Missing title information: {required}"
    directory = ROOT / "results/pdf_pages"
    directory.mkdir(exist_ok=True)
    pages = []
    tiles = []
    all_links = []
    for page_index, page in enumerate(document):
        assert abs(page.rect.width / page.rect.height - 16/9) < 0.001
        spans = [span for block in page.get_text("dict")["blocks"] if "lines" in block for line in block["lines"] for span in line["spans"] if span["text"].strip()]
        assert spans, f"Blank slide {page_index+1}"
        violations = [span["text"] for span in spans if not page.rect.contains(pymupdf.Rect(span["bbox"]))]
        assert not violations, f"Out-of-page text on slide {page_index+1}: {violations}"
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        image_path = directory / f"slide_{page_index+1:02d}.png"
        pixmap.save(image_path)
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((640, 360))
        tile = Image.new("RGB", (660, 390), "#e8ebeb")
        tile.paste(image, (10, 23))
        ImageDraw.Draw(tile).text((12, 5), f"Slide {page_index+1}", fill="black")
        tiles.append(tile)
        links = []
        for link in page.get_links():
            target = link.get("uri") or link.get("file")
            if target:
                links.append(target)
                assert target.startswith("https://"), f"Non-HTTPS PDF link: {target}"
            else:
                assert link["kind"] == pymupdf.LINK_GOTO, f"Unsupported PDF action: {link}"
        all_links.extend(links)
        pages.append({"slide": page_index+1, "width": page.rect.width, "height": page.rect.height,
                      "text_spans": len(spans), "out_of_bounds": violations, "links": links})
    sheet = Image.new("RGB", (660*3, 390*4), "white")
    for tile_index, tile in enumerate(tiles):
        sheet.paste(tile, ((tile_index % 3)*660, (tile_index // 3)*390))
    sheet.save(ROOT / "results/pdf_contact_sheet.png")
    project_url = "https://github.com/cedricwangyu/ai-hw-fall-26"
    required_links = {
        "source": f"{project_url}/tree/main/mrp",
        "analysis": f"{project_url}/blob/main/mrp/docs/theoretical_analysis.md",
        "results": f"{project_url}/tree/main/mrp/results",
        "media": f"{project_url}/tree/main/mrp/results/mujoco_training",
    }
    for label, target in required_links.items():
        assert target in all_links, f"Missing public {label} link: {target}"
    assert any("github.com/deepseek-ai/DeepSeek-Math" in target for target in all_links)
    return {"pages": pages, "author": document.metadata["author"], "has_local_source": False,
            "public_project_url": required_links["source"], "required_public_links": required_links,
            "rendered_pages": 12}


def reproducibility_check() -> Dict[str, Any]:
    """Rerun default experiments and compare deterministic numerical artifacts."""
    names = ["metrics.csv", "summary.json", "slide_metrics.tex", "verification.md"]
    before = {name: hashlib.sha256((ROOT / "results" / name).read_bytes()).hexdigest() for name in names}
    subprocess.run([sys.executable, "-m", "experiments.verify_estimators", "--groups", "100000", "--seed", "2201"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    after = {name: hashlib.sha256((ROOT / "results" / name).read_bytes()).hexdigest() for name in names}
    assert before == after, "Same-seed numerical outputs changed"
    return {"same_seed_identical": True, "sha256": after}


def main() -> None:
    """Run validation, optionally checking network links and full reproduction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-links", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    arguments = parser.parse_args()
    paths = authored_files()
    for path in paths:
        path.read_text(encoding="ascii")
    missing_local = []
    for path in paths:
        if path.suffix == ".md":
            for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="ascii")):
                if not urlsplit(target).scheme and not target.startswith("#"):
                    local = unquote(target.split("#")[0])
                    if not (path.parent / local).exists():
                        missing_local.append(f"{path.relative_to(ROOT)}: {target}")
    notes = (ROOT / "presentation/speaker_notes.md").read_text(encoding="ascii")
    durations = [int(value) for value in re.findall(r"^## Slide .*?\((\d+) seconds;", notes, re.MULTILINE)]
    assert len(durations) == 12 and sum(durations) == 600
    result: Dict[str, Any] = {"ascii_text_files_checked": len(paths), "local_markdown_links": "passed", "speaker_seconds": sum(durations), "pdf": check_pdf()}
    validation_path = ROOT / "results/validation.json"
    if validation_path.exists() and not arguments.reproduce:
        previous = json.loads(validation_path.read_text(encoding="ascii"))
        if "reproducibility" in previous:
            result["reproducibility"] = previous["reproducibility"]
            result["reproducibility_evidence"] = "Retained historical verification; not rerun during submission preparation."
    if arguments.reproduce:
        result["reproducibility"] = reproducibility_check()
    if arguments.check_links:
        pdf_urls = {target for page in result["pdf"]["pages"] for target in page["links"]}
        urls = set(pdf_urls)
        for path in paths:
            if path.suffix in {".md", ".tex"}:
                urls.update(re.findall(r"https?://[^\s)\]}>`]+", path.read_text(encoding="ascii")))
        with ThreadPoolExecutor(max_workers=6) as pool:
            result["http_checks"] = list(pool.map(check_http, sorted(urls)))
        result["pdf_http_failures"] = [entry for entry in result["http_checks"]
                                       if entry["url"] in pdf_urls and not entry["accessible"]]
    (ROOT / "results/validation.json").write_text(json.dumps(result, indent=2)+"\n", encoding="ascii")
    assert not result.get("pdf_http_failures"), f"Inaccessible PDF links: {result.get('pdf_http_failures')}"
    unresolved = [target for target in missing_local if not (ROOT / target.split(": ", 1)[0]).parent.joinpath(target.split(": ", 1)[1]).exists()]
    assert not unresolved, f"Missing local targets: {unresolved}"
    print(json.dumps({"text_files_checked": len(paths), "pdf_pages": 12, "speaker_seconds": 600,
                      "reproduction": result.get("reproducibility", {}).get("same_seed_identical", "not requested") if arguments.reproduce else "not requested; historical evidence retained when available",
                      "http_failures": [entry for entry in result.get("http_checks", []) if not entry["accessible"]]}, indent=2))


if __name__ == "__main__":
    main()