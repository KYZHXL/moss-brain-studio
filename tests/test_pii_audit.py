"""Automated PII, hardcoded personal path, workflow integrity, and PNG metadata zero-leak audit."""
from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]

# Forbidden patterns that must NEVER appear anywhere in the public repository.
FORBIDDEN_PATTERNS = {
    "private_lan_ip": re.compile(r"\b192\.168\.\d+\.\d+\b"),
    "private_username": re.compile(r"snowsalt", re.I),
    "windows_admin_path": re.compile(r"C:\\\\?Users\\\\?Administrator|C:/Users/Administrator", re.I),
    "private_ssh_key_name": re.compile(r"id_ed25519_novel_lan", re.I),
    "linux_media_mount": re.compile(r"/run/media/|新加卷"),
    "private_workspace_path": re.compile(r"Model\.Chrono|ComfyUI-aki|hybrid_t2i_cache", re.I),
    "legacy_phase_hack": re.compile(r"moss-phase2a-training|phase2b_critic|phase3_s\d", re.I),
    "private_third_party_model_names": re.compile(r"FFF_MOSS-Alba|onineko_style", re.I),
    "secret_tokens": re.compile(r"\bhf_[A-Za-z0-9]{10,}\b|\bsk-[A-Za-z0-9]{10,}\b|\bghp_[A-Za-z0-9]{10,}\b"),
}

TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".example", ""}


def _iter_repo_files(root: Path):
    for p in root.rglob("*"):
        if any(part in (".git", "__pycache__", ".pytest_cache", ".venv") for part in p.parts):
            continue
        if p.is_file():
            yield p


def test_zero_pii_or_hardcoded_personal_paths():
    violations = []
    self_path = Path(__file__).resolve()
    for p in _iter_repo_files(REPO_ROOT):
        if p.resolve() == self_path:
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES and p.name not in ("LICENSE", ".gitignore", ".env.example"):
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in FORBIDDEN_PATTERNS.items():
            m = pat.findall(text)
            if m:
                violations.append(f"{p.relative_to(REPO_ROOT)} -> {label}: {sorted(set(m))[:5]}")
    assert not violations, "PII / personal-path leaks detected:\n" + "\n".join(violations)


def test_demo_pngs_have_no_embedded_metadata():
    assets_dir = REPO_ROOT / "assets"
    pngs = sorted(assets_dir.glob("*.png"))
    assert len(pngs) >= 3, "Expected at least 3 stripped demo PNGs in assets/"
    for png in pngs:
        with Image.open(png) as im:
            assert not im.info, f"PNG metadata chunk leaked in {png.name}: {list(im.info.keys())}"


def test_workflows_are_valid_json_with_consistent_links():
    wf_dir = REPO_ROOT / "workflows"
    wfs = sorted(wf_dir.glob("*.json"))
    assert len(wfs) == 3
    for wf in wfs:
        data = json.loads(wf.read_text(encoding="utf-8"))
        node_ids = {n["id"] for n in data["nodes"]}
        link_ids = set()
        for link in data["links"]:
            lid, src_n, _src_s, dst_n, _dst_s, _typ = link
            assert lid not in link_ids, f"Duplicate link id {lid} in {wf.name}"
            link_ids.add(lid)
            assert src_n in node_ids and dst_n in node_ids, f"Broken link {link} in {wf.name}"
        for n in data["nodes"]:
            for inp in n.get("inputs", []):
                if inp.get("link") is not None:
                    assert inp["link"] in link_ids, f"Node {n['id']} missing input link {inp['link']} in {wf.name}"
            for out in n.get("outputs", []):
                for lid in out.get("links", []):
                    assert lid in link_ids, f"Node {n['id']} missing output link {lid} in {wf.name}"
