"""MOSS Brain Studio Unified CLI (`moss-brain`).

Supports BOTH:
  - `mode: local` (default)      — Single-machine GPU execution (loads Visual Brain -> frees VRAM -> renders Paintbrush).
  - `mode: remote_ssh` (optional) — Heterogeneous dual-machine offload (runs Visual Brain on a second machine over SSH).

Subcommands:
  - `init-t2i` : Generate opening shot from a natural prompt + auto-compiled SceneState v1.
  - `init`     : Initialize a storyboard session from an existing image and SceneState JSON.
  - `run`      : Execute one closed-loop edit / cross-shot / control turn with atomic ledger commit.
  - `status`   : Inspect committed session history.
  - `rollback` : Roll back the latest committed turn.
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from moss_brain.brain.worker import run_init_t2i, run_plan_turn
from moss_brain.config import StudioConfig
from moss_brain.contracts.edit_contracts_v3 import (
    SessionLedger,
    TrustedEditContext,
    parse_and_validate_edit_plan_v3,
    scene_state_from_dict,
    scene_state_to_dict,
    sha256_file,
)
from moss_brain.paintbrush.universal_moss_lora import parse_lora_spec
from moss_brain.paintbrush.worker import render_edit_turn, render_t2i


def _ssh_base(cfg: StudioConfig) -> list[str]:
    if not cfg.ssh_host:
        raise ValueError("`ssh_host` (MOSS_BRAIN_SSH_HOST) must be set when mode='remote_ssh'.")
    cmd = ["ssh"]
    if cfg.ssh_key:
        cmd += ["-i", str(Path(cfg.ssh_key).expanduser())]
    cmd.append(cfg.ssh_host)
    return cmd


def _scp_base(cfg: StudioConfig) -> list[str]:
    if not cfg.ssh_host:
        raise ValueError("`ssh_host` (MOSS_BRAIN_SSH_HOST) must be set when mode='remote_ssh'.")
    cmd = ["scp"]
    if cfg.ssh_key:
        cmd += ["-i", str(Path(cfg.ssh_key).expanduser())]
    return cmd


def _run_cmd(cmd: list[str], timeout: int = 600) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if r.stdout:
        print(r.stdout, end="", flush=True)
    if r.returncode != 0:
        if r.stderr:
            print("STDERR:", r.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}")
    return r.stdout


def _remote_env_prefix(cfg: StudioConfig) -> str:
    pairs = dict(cfg.remote_env)
    if cfg.remote_qwen_model_dir:
        pairs.setdefault("MOSS_BRAIN_QWEN_DIR", cfg.remote_qwen_model_dir)
    if cfg.remote_director_lora_dir:
        pairs.setdefault("MOSS_BRAIN_DIRECTOR_LORA", cfg.remote_director_lora_dir)
    if cfg.remote_moss_image_dir:
        pairs.setdefault("MOSS_BRAIN_MOSS_DIR", cfg.remote_moss_image_dir)
    if cfg.remote_isnet_onnx_path:
        pairs.setdefault("MOSS_BRAIN_ISNET_ONNX", cfg.remote_isnet_onnx_path)
    if cfg.local_files_only:
        pairs.setdefault("MOSS_BRAIN_LOCAL_FILES_ONLY", "1")
    return " ".join(f"{k}={shlex.quote(str(v))}" for k, v in pairs.items())


def init_t2i_session(
    session_dir: Path,
    prompt_text: str,
    cfg: StudioConfig,
    seed: int = 1234,
    steps: int = 32,
    cfg_scale: float = 4.0,
    width: int = 832,
    height: int = 1216,
    extra_loras: list[tuple[Path, float]] | None = None,
    renderer=None,
) -> dict:
    session_dir = Path(session_dir).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    t0_dir = session_dir / "turn_00_init_t2i"
    t0_dir.mkdir(parents=True, exist_ok=True)

    if cfg.mode == "local":
        bundle = run_init_t2i(prompt_text, session_dir.name, t0_dir, cfg, skip_encode=False)
    else:
        remote_t0 = f"{cfg.remote_work_dir}/{session_dir.name}_init_t2i"
        _run_cmd(_ssh_base(cfg) + [f"mkdir -p {shlex.quote(remote_t0)}"])
        prompt_file = t0_dir / "prompt.txt"
        prompt_file.write_text(prompt_text.strip() + "\n", encoding="utf-8")
        _run_cmd(_scp_base(cfg) + [str(prompt_file), f"{cfg.ssh_host}:{remote_t0}/prompt.txt"])
        env_prefix = _remote_env_prefix(cfg)
        remote_cmd = (
            f"{env_prefix} {shlex.quote(cfg.remote_python)} -m moss_brain.brain.worker --mode init-t2i "
            f"--prompt-file {shlex.quote(remote_t0 + '/prompt.txt')} "
            f"--shot-id {shlex.quote(session_dir.name)} --out-dir {shlex.quote(remote_t0 + '/out')}"
        ).strip()
        _run_cmd(_ssh_base(cfg) + [remote_cmd], timeout=600)
        _run_cmd(_scp_base(cfg) + [f"{cfg.ssh_host}:{remote_t0}/out/init_t2i_bundle.json", str(t0_dir / "init_t2i_bundle.json")])
        _run_cmd(_scp_base(cfg) + [f"{cfg.ssh_host}:{remote_t0}/out/condition.safetensors", str(t0_dir / "condition.safetensors")])
        bundle = json.loads((t0_dir / "init_t2i_bundle.json").read_text(encoding="utf-8-sig"))

    init_img_dst = session_dir / "turn_00_init.png"
    render_res = render_t2i(
        cond_path=t0_dir / "condition.safetensors",
        out_png=init_img_dst,
        cfg=cfg,
        seed=seed,
        steps=steps,
        cfg_scale=cfg_scale,
        width=width,
        height=height,
        extra_loras=extra_loras,
        renderer=renderer,
    )
    st = scene_state_from_dict(bundle["scene_state_v1"])
    SessionLedger.create(session_dir, st, init_img_dst, session_name=session_dir.name)
    (session_dir / f"state_{st.version}.json").write_text(
        json.dumps(scene_state_to_dict(st), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[STUDIO] init-t2i COMPLETE at {session_dir} (mode={cfg.mode}, version={st.version}, out={init_img_dst})")
    return {"session_dir": str(session_dir), "image_path": str(init_img_dst), "bundle": bundle, "render": render_res}


def execute_turn(
    session_dir: Path,
    user_request: str,
    cfg: StudioConfig,
    authorize_identity: list[str] | None = None,
    seed: int = 1234,
    steps: int = 40,
    cfg_scale: float = 4.0,
    extra_loras: list[tuple[Path, float]] | None = None,
    renderer=None,
) -> dict:
    session_dir = Path(session_dir).resolve()
    ledger = SessionLedger(session_dir / "ledger.json")
    cur = ledger.current
    cur_state = ledger.current_state
    turn_idx = ledger.next_turn_index
    turn_name = f"turn_{turn_idx:02d}"
    turn_dir = session_dir / turn_name
    turn_dir.mkdir(parents=True, exist_ok=True)

    auth_pairs = []
    for spec in authorize_identity or []:
        if "." not in spec:
            raise ValueError(f"--authorize-identity expects entity_id.key, got {spec!r}")
        eid, key = spec.split(".", 1)
        auth_pairs.append([eid.strip(), key.strip()])

    src_local = Path(cur["image_path"])
    anchor_local = Path(cur["identity_anchor_image"])

    if cfg.mode == "local":
        req_obj = {
            "turn_index": turn_idx,
            "source_image": str(src_local),
            "identity_anchor_image": str(anchor_local),
            "scene_state": scene_state_to_dict(cur_state),
            "user_request_zh": user_request,
            "authorized_identity_writes": auth_pairs,
        }
        (turn_dir / "turn_request.json").write_text(
            json.dumps(req_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        bundle = run_plan_turn(req_obj, turn_dir, cfg, skip_encode=False)
    else:
        remote_turn = f"{cfg.remote_work_dir}/{session_dir.name}_{turn_name}"
        _run_cmd(_ssh_base(cfg) + [f"mkdir -p {shlex.quote(remote_turn)}"])
        remote_src = f"{remote_turn}/source.png"
        _run_cmd(_scp_base(cfg) + [str(src_local), f"{cfg.ssh_host}:{remote_src}"])
        if anchor_local.resolve() == src_local.resolve():
            remote_anchor = remote_src
        else:
            remote_anchor = f"{remote_turn}/anchor.png"
            _run_cmd(_scp_base(cfg) + [str(anchor_local), f"{cfg.ssh_host}:{remote_anchor}"])

        req_obj = {
            "turn_index": turn_idx,
            "source_image": remote_src,
            "identity_anchor_image": remote_anchor,
            "scene_state": scene_state_to_dict(cur_state),
            "user_request_zh": user_request,
            "authorized_identity_writes": auth_pairs,
        }
        req_local = turn_dir / "turn_request.json"
        req_local.write_text(json.dumps(req_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _run_cmd(_scp_base(cfg) + [str(req_local), f"{cfg.ssh_host}:{remote_turn}/turn_request.json"])

        env_prefix = _remote_env_prefix(cfg)
        remote_cmd = (
            f"{env_prefix} {shlex.quote(cfg.remote_python)} -m moss_brain.brain.worker --mode plan-turn "
            f"--request {shlex.quote(remote_turn + '/turn_request.json')} --out-dir {shlex.quote(remote_turn + '/out')}"
        ).strip()
        _run_cmd(_ssh_base(cfg) + [remote_cmd], timeout=600)
        _run_cmd(_scp_base(cfg) + [f"{cfg.ssh_host}:{remote_turn}/out/plan_bundle.json", str(turn_dir / "plan_bundle.json")])
        bundle = json.loads((turn_dir / "plan_bundle.json").read_text(encoding="utf-8-sig"))

        if bundle.get("ok") and bundle["audit"].get("execute_paintbrush"):
            _run_cmd(_scp_base(cfg) + [f"{cfg.ssh_host}:{remote_turn}/out/condition.safetensors", str(turn_dir / "condition.safetensors")])
            if bundle.get("stage2_regions_norm"):
                _run_cmd(_scp_base(cfg) + [f"{cfg.ssh_host}:{remote_turn}/out/grounding_overlay.png", str(turn_dir / "grounding_overlay.png")])
            if bundle.get("isnet_report"):
                _run_cmd(_scp_base(cfg) + [f"{cfg.ssh_host}:{remote_turn}/out/isnet_alpha.npy", str(turn_dir / "isnet_alpha.npy")])
                _run_cmd(_scp_base(cfg) + [f"{cfg.ssh_host}:{remote_turn}/out/isnet_preview.png", str(turn_dir / "isnet_preview.png")])

    if not bundle.get("ok"):
        raise RuntimeError(f"Brain planning failed: {bundle}")

    plan = parse_and_validate_edit_plan_v3(bundle["plan"], cur_state)
    ctx = TrustedEditContext(
        source_image_path=str(src_local),
        source_image_sha256=sha256_file(src_local),
        base_state_version=cur_state.version,
        user_request_zh=user_request,
        authorized_identity_writes=frozenset((e, k) for e, k in auth_pairs),
    )
    cand_state, audit = ledger.stage(plan, ctx)

    if not audit["execute_paintbrush"]:
        ev = ledger.commit_noop_or_guard(user_request)
        print(f"[STUDIO] Turn {turn_idx:02d} CONTROL={plan.decision} ({plan.reason_code}) -> 0 GPU calls; state stays {cur_state.version}.")
        return {"turn": turn_name, "decision": plan.decision, "executed_gpu": False, "event": ev}

    ref_local = anchor_local if bundle.get("ref_image_role") == "identity_anchor" else src_local
    out_png = turn_dir / f"{turn_name}_{cand_state.version}.png"
    try:
        render_res = render_edit_turn(
            turn_dir=turn_dir,
            ref_image_path=ref_local,
            plan_bundle=bundle,
            out_png=out_png,
            cfg=cfg,
            seed=seed,
            steps=steps,
            cfg_scale=cfg_scale,
            extra_loras=extra_loras,
            renderer=renderer,
        )
    except Exception as exc:
        ledger.rollback_staged(f"render_error: {exc}")
        raise

    entry = ledger.commit_edit(
        user_request_zh=user_request,
        output_image_path=out_png,
        compiled_instruction_en=bundle["compiled_instruction_en"],
        metrics=render_res,
    )
    (session_dir / f"state_{cand_state.version}.json").write_text(
        json.dumps(scene_state_to_dict(cand_state), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[STUDIO] Turn {turn_idx:02d} COMMITTED {cur_state.version} -> {cand_state.version} "
        f"(route={plan.route_hint}, op={plan.op_kind}, out={out_png})"
    )
    return {"turn": turn_name, "decision": "edit", "executed_gpu": True, "entry": entry, "bundle": bundle}


def _load_cfg_with_overrides(args) -> StudioConfig:
    cfg = StudioConfig.load(getattr(args, "config", None))
    if getattr(args, "mode", None):
        cfg.mode = args.mode
    if getattr(args, "vram_limit_gib", None) is not None:
        cfg.vram_limit_gib = float(args.vram_limit_gib)
    if getattr(args, "paintbrush_offload", None):
        cfg.paintbrush_offload = args.paintbrush_offload
    return cfg


def cmd_init(args) -> None:
    session_dir = Path(args.session).resolve()
    session_dir.mkdir(parents=True, exist_ok=True)
    init_img_dst = session_dir / "turn_00_init.png"
    shutil.copy2(args.image, init_img_dst)
    raw_state = json.loads(Path(args.state).read_text(encoding="utf-8-sig"))
    st = scene_state_from_dict(raw_state)
    SessionLedger.create(session_dir, st, init_img_dst, session_name=args.name or session_dir.name)
    (session_dir / f"state_{st.version}.json").write_text(
        json.dumps(scene_state_to_dict(st), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[STUDIO] Initialized session at {session_dir} (version={st.version}, shot_id={st.shot_id})")


def cmd_init_t2i(args) -> None:
    cfg = _load_cfg_with_overrides(args)
    extra_loras = [parse_lora_spec(s) for s in args.lora]
    init_t2i_session(
        session_dir=Path(args.session),
        prompt_text=args.prompt,
        cfg=cfg,
        seed=args.seed,
        steps=args.steps,
        cfg_scale=args.cfg,
        width=args.width,
        height=args.height,
        extra_loras=extra_loras,
    )


def cmd_run(args) -> None:
    cfg = _load_cfg_with_overrides(args)
    extra_loras = [parse_lora_spec(s) for s in args.lora]
    execute_turn(
        session_dir=Path(args.session),
        user_request=args.request,
        cfg=cfg,
        authorize_identity=args.authorize_identity,
        seed=args.seed,
        steps=args.steps,
        cfg_scale=args.cfg,
        extra_loras=extra_loras,
    )


def cmd_status(args) -> None:
    ledger = SessionLedger(Path(args.session) / "ledger.json")
    print(
        f"Session: {ledger.data['session_name']} | Committed versions: {len(ledger.data['history'])} | "
        f"Total events: {len(ledger.data['events'])}"
    )
    for h in ledger.data["history"]:
        print(
            f"  [{h['version']}] shot={h['shot_id']} op={h.get('op_kind', 'init')} route={h.get('route_selected', '-')} "
            f"img={Path(h['image_path']).name} anchor={Path(h['identity_anchor_image']).name}"
        )


def cmd_rollback(args) -> None:
    ledger = SessionLedger(Path(args.session) / "ledger.json")
    rb = ledger.rollback_last_committed(args.reason)
    print(f"[STUDIO] Rolled back {rb['dropped_version']} -> restored {rb['restored_version']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="MOSS Brain Studio CLI (local single-GPU default + optional SSH offload)")
    ap.add_argument("--config", type=Path, default=None, help="Optional YAML config file (or MOSS_BRAIN_CONFIG)")
    ap.add_argument("--mode", choices=["local", "remote_ssh"], default=None, help="Override execution mode")
    ap.add_argument(
        "--vram-limit-gib",
        type=float,
        default=None,
        help="Optional per-process VRAM ceiling in GiB (e.g. 8.0 for 8 GiB GPUs or strict low-VRAM capping)",
    )
    ap.add_argument(
        "--paintbrush-offload",
        choices=["auto", "none", "balanced", "sequential"],
        default=None,
        help="MOSS-Image Paintbrush offload mode (auto activates pinned-CPU layer streaming on <14 GiB GPUs)",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a session from an existing image + SceneState JSON")
    p_init.add_argument("--session", required=True)
    p_init.add_argument("--image", required=True)
    p_init.add_argument("--state", required=True)
    p_init.add_argument("--name", default="")
    p_init.set_defaults(func=cmd_init)

    p_t2i = sub.add_parser("init-t2i", help="Start a session from text via T2I Director + MOSS-Image-SFT")
    p_t2i.add_argument("--session", required=True)
    p_t2i.add_argument("--prompt", required=True)
    p_t2i.add_argument("--seed", type=int, default=1234)
    p_t2i.add_argument("--steps", type=int, default=32)
    p_t2i.add_argument("--cfg", type=float, default=4.0)
    p_t2i.add_argument("--width", type=int, default=832)
    p_t2i.add_argument("--height", type=int, default=1216)
    p_t2i.add_argument("--lora", action="append", default=[], help="Optional extra MOSS LoRA spec: <path>[:strength]")
    p_t2i.set_defaults(func=cmd_init_t2i)

    p_run = sub.add_parser("run", help="Execute one closed-loop edit / cross-shot / control turn")
    p_run.add_argument("--session", required=True)
    p_run.add_argument("--request", required=True)
    p_run.add_argument("--authorize-identity", action="append", default=[])
    p_run.add_argument("--seed", type=int, default=1234)
    p_run.add_argument("--steps", type=int, default=40)
    p_run.add_argument("--cfg", type=float, default=4.0)
    p_run.add_argument("--lora", action="append", default=[], help="Optional extra MOSS LoRA spec: <path>[:strength]")
    p_run.set_defaults(func=cmd_run)

    p_st = sub.add_parser("status", help="Show committed session history")
    p_st.add_argument("--session", required=True)
    p_st.set_defaults(func=cmd_status)

    p_rb = sub.add_parser("rollback", help="Roll back the latest committed turn")
    p_rb.add_argument("--session", required=True)
    p_rb.add_argument("--reason", default="user_rollback")
    p_rb.set_defaults(func=cmd_rollback)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
