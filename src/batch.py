# -*- coding: utf-8 -*-
"""Long-running multi-chapter batch orchestrator (local sources only, resumable, circuit-breaker).

- Spawns each chapter in an isolated `chapter_worker` subprocess (crash/OOM containment).
- Writes atomic state & heartbeat JSON for external monitoring.
- Resumes automatically: chapters already completed with an existing PDF are skipped;
  in-progress chapters reuse per-page API translation cache via worker state files.
- Circuit breaker: halts on source missing/corrupt, or on persistent worker failures
  (and by default on unresolved QA errors after local self-repair).

Exit codes: 0 = all done; 3 = halted on missing/invalid local source; 4 = halted on worker/QA; 99 = crashed.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bootstrap  # noqa: E402
from local_source import ch_dir_key, ensure_local_chapter, list_images  # noqa: E402


def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def tail_lines(path, n=3):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 8192))
            data = f.read().decode("utf-8", "replace")
        lines = [x.strip() for x in data.splitlines() if x.strip()]
        return lines[-n:]
    except Exception:
        return []


def label_from_name(stem):
    m = re.fullmatch(r"ch(\d+(?:_\d+)?|\d+\.\d+)", stem, re.I)
    if m:
        return m.group(1).replace("_", ".")
    if re.fullmatch(r"\d+(?:\.\d+)?", stem):
        return stem
    return None


def discover_labels(src_root):
    src_root = Path(src_root)
    found = {}
    if not src_root.is_dir():
        return []
    for p in src_root.iterdir():
        label = None
        if p.is_dir():
            label = label_from_name(p.name)
            if label and not list_images(p):
                # subfolder or empty dir: skip empty numeric-looking dirs
                continue
        elif p.suffix.lower() in (".zip", ".cbz"):
            label = label_from_name(p.stem)
        if label is not None:
            found[label] = float(label)
    return sorted(found.keys(), key=lambda s: (found[s], s))


def run_worker_subprocess(python_exe, ch_label, src_dir, work_root, profile_path,
                          out_dir, extras_dir, default_title, translator_mode,
                          log_path, timeout_s, heartbeat_path):
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stale = work_root / "chapter_result.json"
    if stale.exists():
        try:
            stale.unlink()
        except OSError:
            pass

    env = dict(os.environ)
    env.update({
        "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    })
    worker_script = str(Path(HERE) / "chapter_worker.py")
    cmd = [
        python_exe, "-u", worker_script,
        "--ch", str(ch_label), "--src", str(src_dir), "--work-root", str(work_root),
        "--profile", str(profile_path),
        "--out-dir", str(out_dir), "--extras-dir", str(extras_dir),
        "--default-title", default_title, "--translator", translator_mode,
    ]
    t0 = time.time()
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"CMD: {' '.join(cmd)}\nSTART: {now_str()}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=bootstrap.ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            el = time.time() - t0
            if el > timeout_s:
                timed_out = True
                if os.name == "nt":
                    try:
                        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=20)
                    except Exception:
                        proc.kill()
                else:
                    proc.kill()
                break
            write_json_atomic(heartbeat_path, {
                "updated_at": now_str(), "ch": ch_label, "stage": "worker_running",
                "elapsed_s": round(el, 1), "last_log": tail_lines(log_path, 3),
            })
            time.sleep(10)
        rc = proc.poll()
    return rc, timed_out, log_path, round(time.time() - t0, 1)


def run_batch(work, profile_path=None, src_root=None, chapters=None, out_dir=None, extras_dir=None,
              only=None, start_from=None, timeout_s=2400, max_attempts=2, halt_on_qa_error=True,
              translator_mode="vision_api", default_title="本篇", python_exe=None, log_fn=print):
    """Run a sequence of chapters locally. Returns final state dict (does not sys.exit)."""
    cfg = bootstrap.load_config()
    profile_path = profile_path or os.path.join(bootstrap.ROOT, "profiles", f"{work}.json")
    if not os.path.isfile(profile_path):
        raise FileNotFoundError(f"找不到作品配置：{profile_path}")
    src_root = src_root or os.path.join(bootstrap.resolve_root_path(cfg.get("sources_dir", "sources")), work)
    runs_base = Path(bootstrap.resolve_root_path(cfg.get("runs_dir", "runs"))) / work
    out_dir = out_dir or bootstrap.resolve_root_path(cfg.get("out_dir", "output/pdf"))
    extras_dir = extras_dir or bootstrap.resolve_root_path(cfg.get("extras_dir", "output"))
    logs_dir = runs_base / "logs"
    for d in (runs_base, Path(out_dir), Path(extras_dir), logs_dir):
        Path(d).mkdir(parents=True, exist_ok=True)

    state_path = runs_base / "batch_state.json"
    heartbeat_path = runs_base / "batch_heartbeat.json"
    main_log = logs_dir / "batch.log"
    python_exe = python_exe or sys.executable

    def log(msg):
        line = f"[{now_str()}] {msg}"
        log_fn(line)
        with open(main_log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    all_labels = discover_labels(src_root) if chapters is None else [str(c) for c in chapters]
    all_labels = sorted(set(all_labels), key=lambda s: (float(s) if re.fullmatch(r"\d+(\.\d+)?", s) else 1e9, s))
    remaining = list(all_labels)
    if only:
        want = set(str(s) for s in only)
        remaining = [x for x in remaining if x in want]
    if start_from is not None:
        sf = float(start_from)
        remaining = [x for x in remaining if float(x) >= sf]

    try:
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    except Exception:
        state = {}
    state.setdefault("completed", {})
    state.setdefault("chapters", {})
    state.update({
        "work": work, "profile": str(profile_path), "src_root": str(src_root),
        "out_dir": str(out_dir), "order_this_run": remaining,
        "all_labels": all_labels, "status": "running", "halt_reason": None,
        "run_started_at": now_str(), "run_started_ts": time.time(),
    })
    write_json_atomic(state_path, state)
    log(f"=== 批量翻译启动（本地源 {src_root}）：本批 {len(remaining)} 话 {remaining} ===")

    for label in remaining:
        prev = state.get("completed", {}).get(label)
        if prev and prev.get("status") == "ok" and prev.get("pdf") and Path(prev["pdf"]).exists():
            log(f"[断点续跑] 话 {label} 已完成且 PDF 存在，跳过：{prev['pdf']}")
            continue

        t_ch = time.time()
        ch_key = f"ch{ch_dir_key(label)}"
        src_dir = Path(src_root) / ch_key
        work_root = runs_base / ch_key
        state["current"] = label
        state["status"] = "running"
        state["chapters"].setdefault(label, {})
        state["chapters"][label].update({"status": "resolving_source", "started_at": now_str()})
        write_json_atomic(state_path, state)

        # 1. Resolve local source images (folder or zip); never write into user's source folders
        resolved_src = None
        last_src_err = ""
        explicit_cands = []
        for base_dir in dict.fromkeys([str(src_root), str(runs_base.parent.parent / 'sources' / work)]):
            for nm in dict.fromkeys((f"ch{ch_dir_key(label)}", f"ch{label}")):
                for cand in (Path(base_dir) / nm, Path(base_dir) / f"{nm}.zip", Path(base_dir) / f"{nm}.cbz"):
                    if cand.exists() and str(cand) not in explicit_cands:
                        explicit_cands.append(str(cand))
        for cand in explicit_cands:
            try:
                resolved_src = ensure_local_chapter(
                    work, label, src_arg=cand, dest_dir=str(work_root / "source_pages"),
                )
                if list_images(resolved_src):
                    break
            except Exception as e:
                last_src_err = f"{type(e).__name__}: {e}"
                log(f"[源图告警] 话 {label} 候选 {cand} 不可用：{last_src_err}")
        if not resolved_src or not list_images(resolved_src):
            state["status"] = "HALTED"
            state["halt_reason"] = f"话 {label} 本地原图缺失或无法读取：{last_src_err}"
            state["chapters"][label].update({"status": "halted_source", "error": last_src_err})
            write_json_atomic(state_path, state)
            log(f"[熔断停机] {state['halt_reason']}")
            return state

        state["chapters"][label].update({
            "status": "translating", "src": resolved_src, "expected_pages": len(list_images(resolved_src)),
        })
        write_json_atomic(state_path, state)

        # 2. Isolated worker subprocess with bounded retries
        final_res = None
        halt_now = False
        last_log_path = logs_dir / f"batch_{ch_key}.log"
        for attempt in range(1, max_attempts + 1):
            log(f"[话 {label}] 启动 worker 第 {attempt}/{max_attempts} 次")
            rc, timed_out, log_path, wall_s = run_worker_subprocess(
                python_exe, label, resolved_src, work_root, profile_path, out_dir, extras_dir,
                default_title, translator_mode, last_log_path, timeout_s, heartbeat_path,
            )
            res_fp = work_root / "chapter_result.json"
            res = json.loads(res_fp.read_text(encoding="utf-8")) if res_fp.exists() else {}
            log(f"[话 {label}] worker 第 {attempt} 次结束：rc={rc}, timed_out={timed_out}, wall={wall_s}s, status={res.get('status')}")

            if rc == 0 and res.get("status") == "ok":
                final_res = res
                break
            if rc == 20 and res.get("status") in ("qa_issues", "incomplete_output") and halt_on_qa_error:
                state["status"] = "HALTED"
                state["halt_reason"] = f"话 {label} 本地自修后仍有 QA 错误（qa_errors={res.get('qa_errors')}），已熔断停机待人工审校。"
                state["chapters"][label].update({
                    "status": "halted_qa", "result": res, "worker_wall_s": wall_s, "log": str(log_path),
                })
                write_json_atomic(state_path, state)
                log(f"[熔断停机] {state['halt_reason']}")
                halt_now = True
                break
            if rc == 20 and res:
                # --continue-on-qa-error mode: record result and proceed to next chapter
                final_res = res
                final_res["continued_with_qa_issues"] = True
                break
            log(f"[话 {label}] worker 第 {attempt} 次未成功（rc={rc}, timed_out={timed_out}, err={res.get('error')}）。")
            time.sleep(15)
            if attempt == max_attempts:
                state["status"] = "HALTED"
                state["halt_reason"] = f"话 {label} worker 连续 {max_attempts} 次未成功（最后 rc={rc}, timed_out={timed_out}）。"
                state["chapters"][label].update({
                    "status": "halted_worker", "result": res, "worker_wall_s": wall_s, "log": str(log_path),
                })
                write_json_atomic(state_path, state)
                log(f"[熔断停机] {state['halt_reason']}")
                halt_now = True
        if halt_now:
            return state

        final_res["wall_total_ch_s"] = round(time.time() - t_ch, 1)
        final_res["finished_at"] = now_str()
        state["completed"][label] = final_res
        state["chapters"][label].update({
            "status": "done_with_qa_issues" if final_res.get("continued_with_qa_issues") else "done",
            "result": final_res,
        })
        write_json_atomic(state_path, state)
        log(f"[话 {label}] 结束！PDF={final_res.get('pdf')} QA={final_res.get('qa_errors')}/{final_res.get('qa_warnings')} "
            f"页数={final_res.get('pages')} 本话耗时={final_res['wall_total_ch_s']}s")

    state["status"] = "completed_all"
    state["current"] = None
    state["run_finished_at"] = now_str()
    state["run_total_s"] = round(time.time() - state["run_started_ts"], 1)
    write_json_atomic(state_path, state)
    write_json_atomic(heartbeat_path, {"updated_at": now_str(), "stage": "completed_all", "completed_chapters": len(state["completed"])})
    log(f"=== 本批全部结束！累计记录完成 {len(state['completed'])}/{len(all_labels)} 话，耗时 {state['run_total_s']}s ===")
    return state


def main():
    ap = argparse.ArgumentParser(prog="batch")
    ap.add_argument("--work", required=True, help="作品 key（对应 profiles/<work>.json 和 sources/<work>/）")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--src-root", default=None, help="本地原图根目录（子目录 ch1, ch2... 或 ch1.zip），不填则用 sources/<work>/")
    ap.add_argument("--only", default=None, help="只跑指定话号，逗号分隔，如 1,2,3.5")
    ap.add_argument("--start-from", default=None, help="从指定话号开始往后跑")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--extras-dir", default=None)
    ap.add_argument("--timeout-s", type=int, default=2400, help="单话子进程超时秒数（默认 2400）")
    ap.add_argument("--max-attempts", type=int, default=2, help="非 QA 类失败的最大尝试次数（默认 2）")
    ap.add_argument("--continue-on-qa-error", action="store_true", help="QA 自修后仍残留错误也继续下一话（默认熔断停机）")
    ap.add_argument("--translator", default="vision_api", choices=["vision_api", "text_api", "manual", "machine"])
    ap.add_argument("--default-title", default="本篇")
    args = ap.parse_args()

    only = args.only.split(",") if args.only else None
    try:
        st = run_batch(
            work=args.work, profile_path=args.profile, src_root=args.src_root, only=only,
            start_from=args.start_from, out_dir=args.out_dir, extras_dir=args.extras_dir,
            timeout_s=args.timeout_s, max_attempts=args.max_attempts,
            halt_on_qa_error=not args.continue_on_qa_error, translator_mode=args.translator,
            default_title=args.default_title,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(99)
    sys.exit(0 if st.get("status") == "completed_all" else (3 if "原图" in (st.get("halt_reason") or "") else 4))


if __name__ == "__main__":
    main()
