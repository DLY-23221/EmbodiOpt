"""Preview and remove redundant AS2 survey/track archives from this checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = Path.home() / "下载"
MISSION = re.compile(r"AS2_R6_63_mission_[a-f0-9]{32}")
TASKS = {("SURVEY", "survey"), ("TRACK", "track")}


def git_files(root):
    output = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--", "runs", "reports/localization"])
    return {root / name.decode() for name in output.split(b"\0") if name}


def file_ok(path):
    return (path.is_file() and path.resolve() == path and stat.S_ISREG(path.lstat().st_mode))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def completed(run):
    summary, finish = (run / "report" / name for name in ("summary.json", "finish.json"))
    if not all(file_ok(p) for p in (summary, finish)):
        return False
    data = json.loads(summary.read_bytes())
    task = data.get("mission78") or {}
    return (data.get("mode") == "observe" and data.get("preview") is True
            and task.get("kind") == "station" and bool(task.get("outcome"))
            and (task.get("station"), task.get("operation")) in TASKS
            and float(json.loads(finish.read_bytes())["end"]) > 0)


def plan(root, downloads, *, tracked):
    """Only include regular project files with separate, byte-identical copies."""
    candidates = {}
    for run in sorted((root / "runs").glob("AS2_R6_63_mission_*")):
        if not MISSION.fullmatch(run.name) or run.resolve() != run:
            continue
        archive = run / (run.name + "_report.zip")
        copy = downloads / archive.name
        try:
            if archive in tracked or not completed(run):
                continue
            if not file_ok(archive) or not file_ok(copy) or archive.samefile(copy):
                continue
            attr = archive.stat()
            if attr.st_nlink != 1 or attr.st_size != copy.stat().st_size:
                continue
            checksum = digest(archive)
            if checksum != digest(copy):
                continue
            with zipfile.ZipFile(copy) as z:
                if z.read("summary.json") != (run / "report/summary.json").read_bytes():
                    continue
            candidates[archive] = dict(sha256=checksum, size=attr.st_size,
                                       blocks=attr.st_blocks, inode=attr.st_ino, mtime=attr.st_mtime_ns)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, zipfile.BadZipFile):
            continue
    return candidates


def apply(root, downloads, proposed, *, tracked):
    current = plan(root, downloads, tracked=tracked)
    if current != proposed:
        raise ValueError("文件或备份有变化，已取消，请重新预览")
    for path, info in current.items():
        copy = downloads / path.name
        if (not file_ok(path) or not file_ok(copy) or path.stat().st_ino != info["inode"]
                or path.samefile(copy) or digest(copy) != info["sha256"] or digest(path) != info["sha256"]):
            raise ValueError(f"文件或备份有变化，已停止 {path}")
        path.unlink()


# Derived outputs never include user annotations, query captures or motion files.
GENERATED = re.compile(
    r"(?:(?:reference|segment_[0-9]{3})/)?(?:"
    r"(?:ref|sample)_[0-9]{4}\.npz|(?:places91|current|evidence)\.npz|"
    r"(?:survey|session|atlas|trajectory|review|lidar-check|recovery|progress)\.json|"
    r"(?:coverage|current|track|preview)\.png|preview\.ply|(?:zones|index)\.html)")
SAMPLE = re.compile(r"sample_[0-9]{4}\.npz")
GENERATED_DIR = re.compile(r"(?:atlas|survey|rebuild)_[0-9a-f]{32}")


def metadata(path):
    if not file_ok(path):
        return {}
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"无效的建图清单 {path}")
    return value


def entry(path, reason, backup=""):
    attr = path.stat()
    return dict(sha256=digest(path), size=attr.st_size, blocks=attr.st_blocks,
                inode=attr.st_ino, mtime=attr.st_mtime_ns, reason=reason, backup=backup)


def archived_logs(run, downloads, tracked, empty):
    """Keep anything required by submaps88, recover91 or a more recent capture."""
    zpath = downloads / (run.name + "_report.zip")
    report = run / "report"
    if not file_ok(zpath):
        return {}
    names = {"joint_state29.jsonl", "nav50.jsonl", "camera.jsonl", "cloud.jsonl"}
    if empty:
        names.update({"trace.jsonl", "sport_state.jsonl"})
    result = {}
    with zipfile.ZipFile(zpath) as z:
        if (len(set(z.namelist())) != len(z.namelist()) or
                z.read("summary.json") != (report/"summary.json").read_bytes()):
            return {}
        for name in sorted(names.intersection(z.namelist())):
            p = report / name
            if (p in tracked or not file_ok(p) or p.stat().st_nlink != 1 or
                    p.stat().st_size != z.getinfo(name).file_size or not p.stat().st_size):
                continue
            h = hashlib.sha256()
            with z.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            detail = entry(p, "已归档日志", str(zpath))
            if h.hexdigest() == detail["sha256"]:
                result[p] = detail
    return result


def unused(root, downloads, *, tracked):
    loc = root / "reports/localization"
    if not loc.is_dir() or loc.resolve() != loc:
        return {}
    groups = [d for d in sorted(loc.iterdir()) if GENERATED_DIR.fullmatch(d.name)
              and d.is_dir() and not d.is_symlink()]
    runs = {p.name[-32:]: p for p in (root/"runs").glob("AS2_R6_63_mission_*")
            if MISSION.fullmatch(p.name) and p.resolve()==p and completed(p)}
    # Keep all fused maps, their parent atlases, source surveys and nested observations.
    protected, revisions, sources = set(), {}, set()
    for d in groups:
        if (d/"fusion92.json").exists():
            fusion = metadata(d/"fusion92.json")
            protected.update((d.name, fusion["base"], fusion["donor"]))
        for name in ("session.json","atlas.json"):
            doc = metadata(d/name)
            protected.update(doc.get(k,"") for k in ("parent","source"))
    for d in groups:
        if d.name not in protected or not d.name.startswith("atlas_"):
            continue
        info = metadata(d/"atlas.json")
        if info.get("revision") and file_ok(d/"current.npz"):
            revisions[info["revision"]] = digest(d/"current.npz")
        sources.add(info.get("source"))
    # A resumed survey can be thrown away only if it added no samples at all.
    empty, keep = set(), set()
    for d in groups:
        if not d.name.startswith("survey_"):
            continue
        task = runs.get(d.name[7:])
        parent = metadata(d/"session.json")
        samples = list(d.glob("sample_*.npz"))
        ref = parent.get("parent","")
        unchanged = (d.name not in protected and task is not None and
                     metadata(task/"report/summary.json")["mission78"]["operation"]=="survey"
                     and parent.get("inherited")==len(samples)
                     and all(p.name in ("session.json","progress.json","preview.png")
                             or SAMPLE.fullmatch(p.name) for p in d.iterdir())
                     and (not samples or (re.fullmatch(r"survey_[0-9a-f]{32}",ref)
                          and all(file_ok(p) and file_ok(loc/ref/p.name)
                                  and digest(p)==digest(loc/ref/p.name) for p in samples))))
        if unchanged:
            empty.add(d.name)
        else:
            keep.add(d.name)
    backups = {}
    for d in groups:
        if d.name in keep | protected:
            for p in sorted(d.rglob("sample_*.npz")):
                if file_ok(p):
                    backups[digest(p)] = str(p)
    todo = {}
    for d in groups:
        if d.name in protected or d.name in keep:
            continue
        if d.name in empty:
            reason = "未增加观测的采集"
        elif d.name.startswith("rebuild_"):
            reason = "旧重建副本"
            if not file_ok(d/"survey.json") or not file_ok(d/"session.json"):
                continue
        else:
            info = metadata(d/"atlas.json")
            if (info.get("candidate_only") is not True or not file_ok(d/"current.npz")
                    or revisions.get(info.get("revision")) != digest(d/"current.npz")):
                continue
            reason = "已有同版本底图的副本"
        batch = {}
        for p in sorted(d.rglob("*")):
            rel = p.relative_to(d).as_posix()
            if p.is_dir() and not p.is_symlink() and re.fullmatch(r"reference|segment_[0-9]{3}",rel):
                continue
            if (not GENERATED.fullmatch(rel) or not file_ok(p) or p in tracked or
                    p.stat().st_nlink != 1):
                break
            item = entry(p,reason)
            if SAMPLE.fullmatch(p.name):
                if item["sha256"] not in backups:
                    break
                item["backup"] = backups[item["sha256"]]
            batch[p] = item
        else:
            if d.name in empty or any(SAMPLE.fullmatch(p.name) for p in batch):
                todo.update(batch)
    for key, run in runs.items():
        name = "survey_"+key
        if name in sources:
            continue
        try:
            todo.update(archived_logs(run, downloads, tracked, name in empty))
        except (KeyError, OSError, zipfile.BadZipFile):
            continue
    return todo


def clean_unused(root, downloads, proposed, *, tracked):
    current = unused(root, downloads, tracked=tracked)
    if current != proposed:
        raise ValueError("清单或留存副本发生变化，未清理")
    if not current:
        return
    # Small generated products and metadata can be recovered even after cleanup.
    dest = root/"reports/scan_cleanup"
    if dest.resolve() != dest:
        raise ValueError("备查目录不能是链接")
    dest.mkdir(mode=0o700, exist_ok=True)
    from uuid import uuid4
    archive = dest / (uuid4().hex+".zip")
    manifest = {str(p.relative_to(root)): item for p,item in current.items()}
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("cleanup.json",json.dumps(manifest,ensure_ascii=False,indent=2))
        for name,item in manifest.items():
            if not item["backup"]:
                z.write(root/name,name)
    with zipfile.ZipFile(archive) as z:
        for name,item in manifest.items():
            if not item["backup"] and hashlib.sha256(z.read(name)).hexdigest()!=item["sha256"]:
                raise ValueError("备查副本校验失败，未清理")
    print("已保存清理记录和中间结果",archive)
    if current != unused(root, downloads, tracked=tracked):
        raise ValueError("清单或副本发生变化，未清理")
    parents = set()
    loc = root / "reports/localization"
    for p,item in current.items():
        if not file_ok(p) or p.stat().st_ino != item["inode"] or digest(p) != item["sha256"]:
            raise ValueError(f"文件发生变化，已停止 {p}")
        p.unlink()
        if loc in p.parents:
            parents.add(p.parent)
            parents.add(loc/p.relative_to(loc).parts[0])
    for directory in sorted(parents,key=lambda x:-len(x.parts)):
        if directory.is_dir() and not directory.is_symlink() and not any(directory.iterdir()):
            directory.rmdir()


def main():
    parser = argparse.ArgumentParser(description="清理建图和定位重复包。默认只预览，保留下载目录副本和原始扫描。")
    parser.add_argument("--apply", metavar="清单编号", help="仅执行与预览清单完全一致的清理")
    parser.add_argument("--unused", action="store_true", help="检查没有新增的采集、重复中间图和已有归档的冗余日志")
    args = parser.parse_args()
    select, execute = (unused, clean_unused) if args.unused else (plan, apply)
    todo = select(ROOT, DOWNLOADS, tracked=git_files(ROOT))
    entries = {str(p.relative_to(ROOT)): detail for p,detail in todo.items()}
    token = hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()[:16]
    totals = {}
    for key,detail in entries.items():
        category = detail.get("reason","重复报告压缩包")
        name = key.split("/")[2 if key.startswith("reports/") else 1]
        totals[category,name] = totals.get((category,name),0) + detail["blocks"]*512
    for (category,name),amount in sorted(totals.items()):
        print(f"{amount/2**20:7.1f} MiB  {category}  {name}")
    size = sum(row["blocks"]*512 for row in todo.values()) / 2**20
    print(f"候选文件 {len(todo)} 个，合计 {size:.1f} MiB")
    if args.apply is not None:
        if token != args.apply:
            parser.error("与预览清单不同，未删除")
        execute(ROOT, DOWNLOADS, todo, tracked=git_files(ROOT))
        if args.unused:
            print("清理完成，未操作下载目录和回收站。")
        else:
            print("清理完成。执行时已核验副本目录", DOWNLOADS)
    elif todo:
        print("只读预览，清单编号", token)


if __name__ == "__main__":
    main()
