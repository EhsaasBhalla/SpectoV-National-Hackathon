"""Download latest completed V3 INFERA artifacts from Weights & Biases over authenticated HTTPS GraphQL."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote

import requests
from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]

_GQL_ARTIFACT_FILES = """
query($ent: String!, $proj: String!, $art: String!, $after: String) {
  project(name: $proj, entityName: $ent) {
    artifact(name: $art) {
      id
      versionIndex
      digest
      size
      fileCount
      metadata
      aliases { alias }
      files(first: 200, after: $after) {
        pageInfo {
          hasNextPage
          endCursor
        }
        edges {
          node {
            name
            url
            directUrl
            sizeBytes
          }
        }
      }
    }
  }
}
"""


def _fetch_artifact_manifest(api_key: str, entity: str, project: str, artifact_ref: str) -> Dict[str, Any]:
    files: List[Dict[str, Any]] = []
    after: Optional[str] = None
    art_meta: Dict[str, Any] = {}

    while True:
        resp = requests.post(
            "https://api.wandb.ai/graphql",
            auth=("api", api_key),
            json={
                "query": _GQL_ARTIFACT_FILES,
                "variables": {
                    "ent": entity,
                    "proj": project,
                    "art": artifact_ref,
                    "after": after,
                },
            },
            timeout=60,
        )
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("errors"):
            raise RuntimeError(f"W&B GraphQL error for {artifact_ref}: {payload['errors']}")
        art = (payload.get("data") or {}).get("project", {}).get("artifact")
        if not art:
            raise RuntimeError(f"Artifact not found: {entity}/{project}/{artifact_ref}")
        if not art_meta:
            art_meta = {
                "id": art.get("id"),
                "version": f"v{art.get('versionIndex')}",
                "digest": art.get("digest"),
                "size": art.get("size"),
                "fileCount": art.get("fileCount"),
                "aliases": [a["alias"] for a in (art.get("aliases") or [])],
            }
        conn = art["files"]
        for edge in conn.get("edges") or []:
            files.append(edge["node"])
        pi = conn.get("pageInfo") or {}
        if not pi.get("hasNextPage"):
            break
        after = pi.get("endCursor")

    art_meta["files"] = files
    return art_meta


def download_artifact(
    api_key: str,
    entity: str,
    project: str,
    artifact_ref: str,
    dest_dir: Path,
    *,
    strip_prefix: str = "",
) -> Dict[str, Any]:
    meta = _fetch_artifact_manifest(api_key, entity, project, artifact_ref)
    stage_dir = dest_dir.with_name(f".{dest_dir.name}.staging")
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    downloaded = 0
    for node in meta["files"]:
        rel_name = str(node["name"]).lstrip("/")
        if strip_prefix and rel_name.startswith(strip_prefix):
            rel_name = rel_name[len(strip_prefix) :]
        out_path = (stage_dir / rel_name).resolve()
        if stage_dir.resolve() not in out_path.parents and out_path != stage_dir.resolve():
            raise RuntimeError(f"Blocked unsafe artifact path traversal: {node['name']}")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        dl_url = node.get("directUrl") or node.get("url")
        if not dl_url:
            raise RuntimeError(f"No download URL returned for {artifact_ref}/{node['name']}")

        # Direct Google/GCS signed URLs succeed directly; W&B relay URLs accept basic auth.
        with session.get(dl_url, stream=True, timeout=180) as r:
            if r.status_code in (401, 403):
                r = session.get(dl_url, auth=("api", api_key), stream=True, timeout=180)
            r.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        downloaded += 1

    if dest_dir.exists():
        shutil.rmtree(dest_dir, ignore_errors=True)
    stage_dir.rename(dest_dir)
    meta["downloaded_count"] = downloaded
    meta["dest_dir"] = str(dest_dir)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull latest completed W&B V3 model & replay artifacts locally.")
    parser.add_argument("--entity", default="ehsaas-bhalla-indian-institute-of-technology-madras")
    parser.add_argument("--project", default="infera")
    parser.add_argument("--v3-model", default="infera-model:v3-grandmaster")
    parser.add_argument("--v2-model", default="infera-model:v2-masked-latent")
    parser.add_argument("--replay", default="infera-replay-bundle:v3-grandmaster")
    parser.add_argument("--eval-art", default="infera-evaluation-v3:latest")
    parser.add_argument("--stress-art", default="infera-stress-eval-v3:latest")
    args = parser.parse_args()

    load_dotenv(BACKEND_ROOT / ".env", override=True)
    api_key = os.environ.get("WANDB_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("WANDB_API_KEY missing in environment or backend/.env")

    root = BACKEND_ROOT / "local_artifacts"
    catalog = root / "catalog"
    versions = catalog / "versions"
    versions.mkdir(parents=True, exist_ok=True)

    m_v3 = download_artifact(
        api_key, args.entity, args.project, args.v3_model, versions / "v3-grandmaster", strip_prefix="model_export/"
    )
    print(f"[W&B PULL] {args.v3_model} -> {m_v3['version']} ({m_v3['downloaded_count']} files)")

    # Mirror V3 into default local_artifacts/model_export as well
    model_export = root / "model_export"
    if model_export.exists():
        shutil.rmtree(model_export, ignore_errors=True)
    shutil.copytree(versions / "v3-grandmaster", model_export)

    m_v2 = download_artifact(
        api_key, args.entity, args.project, args.v2_model, versions / "v2-masked-latent", strip_prefix="model_export/"
    )
    print(f"[W&B PULL] {args.v2_model} -> {m_v2['version']} ({m_v2['downloaded_count']} files)")

    baseline_export = root / "model_export_baseline"
    if baseline_export.exists():
        shutil.rmtree(baseline_export, ignore_errors=True)
    shutil.copytree(versions / "v2-masked-latent", baseline_export)

    aliases = {
        "v3-grandmaster": "v3-grandmaster",
        "production": "v3-grandmaster",
        "best-validation": "v3-grandmaster",
        "candidate": "v3-grandmaster",
        "v2-masked-latent": "v2-masked-latent",
        "staging": "v2-masked-latent",
    }
    (catalog / "aliases.json").write_text(json.dumps(aliases, indent=2, sort_keys=True), encoding="utf-8")

    rep_meta = download_artifact(
        api_key, args.entity, args.project, args.replay, root / "replay_bundle", strip_prefix="replay_bundle/"
    )
    print(f"[W&B PULL] {args.replay} -> {rep_meta['version']} ({rep_meta['downloaded_count']} files)")

    eval_stage = root / ".eval_v3_stage"
    download_artifact(api_key, args.entity, args.project, args.eval_art, eval_stage)
    dest_eval = root / "replay_bundle" / "evaluation"
    dest_eval.mkdir(parents=True, exist_ok=True)
    for item in eval_stage.iterdir():
        if item.is_file():
            shutil.copy2(item, dest_eval / item.name)
    shutil.rmtree(eval_stage, ignore_errors=True)

    stress_stage = root / ".stress_v3_stage"
    download_artifact(api_key, args.entity, args.project, args.stress_art, stress_stage)
    for item in stress_stage.iterdir():
        if item.is_file():
            shutil.copy2(item, dest_eval / item.name)
    shutil.rmtree(stress_stage, ignore_errors=True)

    print("[W&B PULL] Completed V3 synchronization into backend/local_artifacts/")


if __name__ == "__main__":
    main()
