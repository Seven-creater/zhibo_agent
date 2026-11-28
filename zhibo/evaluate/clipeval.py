"""成片测评（EVO-036）：python -m zhibo clipeval --run runs/<名> --data data/<集>。

对一次运行出的竖屏成片做三类测评，不需要人工标注：
1. 质量
   - 自动质检（不用模型）：时长、音画同步残差、开头结尾是不是切在半句里、黑屏、静音、画面冻结、响度、笑声位置、
     字幕重识别改了多少；做法参考 hotclip 的"出片自我质检"（黑屏、长静音、冻结、响度、时长、切点半词）；
   - 模型评审：把成片交给多模态模型，按固定评分表打分（好笑、完整、开头、结尾、画面、标题、字幕、音画同步）、
     判断能不能发、列出问题。两种引擎（`clipeval.judge`）：
     - qwen_omni：阿里百炼 qwen3.8-omni-flash，视频连同声音一起理解，是真正的全模态评审；要 DASHSCOPE_API_KEY。
       2026-11-29 实测：纯黑画面加原声的视频，它能逐句写出说的话；
     - 默认 auto：有 DASHSCOPE_API_KEY 用 qwen_omni，否则用 glm_video；
     - glm_video：智谱 GLM-5.3-Flash 看视频画面。2026-11-28 实测它听不到视频里的声音，单独传声音也被接口拒绝，
       所以把成片的文字稿（带时间）和笑声时间线一起给它；字幕准不准、音画同不同步它判断不了，这两项不打分。
       判定和剪辑方案也是 GLM 出的，自己评自己会偏宽，报告里会注明。
   - 同类项目的经验（hotclip 2026-08 调研引用的多份评测）：模型给的"爆款分"只能用来排序，不能当成绝对承诺；
     更有用的是"可发布率"。所以报告以可发布率和问题类型为主，分数只作相对比较。
2. 性能：候选多少、接受多少、各种拒绝原因、模型评审的可发布率、判定给的好笑分和评审给的好笑分一致不一致。
3. 效率：整次运行耗时、处理速度（录像时长 / 运行耗时）、各阶段耗时、峰值内存、模型调用次数和 token、测评本身的耗时。

模型评审走请求账本：键里有评分表版本 EVAL_REV 和视频的 sha256，重跑时直接回放；改了评分表要改 EVAL_REV。
产出 runs/<名>/clipeval/report.md 和 clipeval.json。
"""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core import media
from ..core.ledger import Ledger
from ..core.models import read_jsonl
from ..edit.evidence import LAUGH_MARK
from ..ingest.sources import ReplaySource

EVAL_REV = "2026-11-29c"
SCORE_KEYS = [("humor", "好笑"), ("complete", "笑点完整"), ("hook", "开头"), ("ending", "结尾"),
              ("visual", "画面"), ("title", "标题"), ("caption", "字幕"), ("sync", "音画同步")]
ISSUE_TYPES = ["没笑点", "老粉才懂", "铺垫不全", "没切到动作", "开头拖", "结尾拖", "切断半句", "字幕错", "音画不同步",
               "画面看不清", "标题不符", "其他"]
PROVIDERS = {
    # GLM-5.3-Flash 只能开思考；2026-11-29 实测 max_tokens 6000 全被思考用完、正文为空，所以压低思考强度、放宽上限
    "glm_video": {"base": "https://api.z.ai/api/coding/paas/v4", "model": "glm-5.3-flash", "key": "ZHIPU_API_KEY",
                  "hears_audio": False, "stream": False, "video_prefix": "data:video/mp4;base64,",
                  "extra": {"max_tokens": 16000, "reasoning_effort": "low"}},
    # 请求写法照用户的 agentic-video 项目（omni_story/api.py 的 QwenAPI）：qwen3.8-omni-flash、非流式、温度 0、关思考、
    # JSON 输出、视频 base64 内嵌（编码后 < 10 MB）、每秒 2 帧
    "qwen_omni": {"base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen3.8-omni-flash",
                  "key": "DASHSCOPE_API_KEY", "hears_audio": True, "stream": False, "video_prefix": "data:;base64,",
                  "fps": 2.0, "extra": {"max_tokens": 6000, "temperature": 0, "reasoning_effort": "none",
                                        "response_format": {"type": "json_object"}, "modalities": ["text"]}},
}


# ---------------------------------------------------------------- 自动质检

def _ffmpeg_scan(path: Path) -> Dict[str, Any]:
    """一遍 ffmpeg 同时跑黑屏、冻结、静音、响度检测，解析 stderr。"""
    r = subprocess.run([media.ffmpeg(), "-hide_banner", "-nostats", "-i", str(path),
                        "-vf", "blackdetect=d=0.5:pix_th=0.10,freezedetect=n=0.003:d=2",
                        "-af", "silencedetect=n=-45dB:d=2,ebur128", "-f", "null", "-"],
                       capture_output=True, text=True)
    err = r.stderr
    black = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", err)]
    fs = [float(x) for x in re.findall(r"freeze_start: ([\d.]+)", err)]
    fe = [float(x) for x in re.findall(r"freeze_end: ([\d.]+)", err)]
    ss = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", err)]
    se = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", err)]
    lufs = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
    dur = media.probe(path)["duration"] or 0.0
    return {
        "black_seconds": round(sum(b - a for a, b in black), 2),
        "freeze": [[round(a, 1), round(fe[i] if i < len(fe) else dur, 1)] for i, a in enumerate(fs)],
        "silence": [[round(a, 1), round(se[i] if i < len(se) else dur, 1)] for i, a in enumerate(ss)],
        "lufs": float(lufs[-1]) if lufs else None,
        "duration": round(dur, 2),
    }


def _sync_residual(path: Path, c: Dict[str, Any], rows: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """成片原声重新识别（SenseVoice），和逐句稿逐句对上，看人说话比字幕晚多少秒（EVO-033 的同一套做法）。"""
    try:
        from ..edit.avsync import _pcm, _transcriber, match_offsets
    except ImportError:
        return None
    tr = _transcriber(cfg)
    if tr is None:
        return None
    x = _pcm(path, 0, 600)
    tr.reset()
    heard = tr.feed(x) + tr.flush()
    offs = match_offsets(heard, rows, c["start"], 6, 2, 0.5)
    if not offs:
        return None
    return {"median": round(statistics.median(offs), 2), "offsets": offs}


def auto_checks(c: Dict[str, Any], v: Dict[str, Any], vpath: Path, rows: List[Dict[str, Any]],
                perception: Dict[int, Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    j, e = c.get("judge") or {}, cfg.get("clipeval", {})
    scan = _ffmpeg_scan(vpath)
    fails, warns = [], []
    dur = scan["duration"]
    visual = j.get("payoff") == "画面"
    hi = float(cfg["judge"].get("visual_clip_max_seconds" if visual else "clip_max_seconds", 25))
    lo = float(cfg["judge"].get("clip_min_seconds", 8))
    if not (lo - 0.5 <= dur <= hi + 1.5):
        fails.append(f"时长 {dur:.1f} 秒，不在 {lo:g}～{hi:g} 秒内")
    elif dur > float(e.get("target_max_seconds", 20)) + 5:
        warns.append(f"时长 {dur:.1f} 秒，比 20 秒左右的目标长")
    if scan["black_seconds"] > 0.5:
        fails.append(f"黑屏 {scan['black_seconds']} 秒")
    for a, b in scan["silence"]:
        warns.append(f"{a:.1f}～{b:.1f} 秒几乎没声音")
    for a, b in scan["freeze"]:
        warns.append(f"{a:.1f}～{b:.1f} 秒画面不动")
    lufs = scan["lufs"]
    if lufs is not None and not (float(e.get("lufs_min", -20)) <= lufs <= float(e.get("lufs_max", -9))):
        warns.append(f"响度 {lufs:.1f} LUFS，偏{'小' if lufs < -20 else '大'}（短视频常用 -14 左右）")
    # 切点：逐句稿里跨过片头、片尾的句子
    inside = [s for s in rows if s["end"] > c["start"] and s["start"] < c["end"]]
    cut_in = [s for s in inside if s["start"] < c["start"] - 0.3]
    cut_out = [s for s in inside if s["end"] > c["end"] + 0.3]
    if cut_in:
        warns.append(f"开头切在半句里：「{cut_in[0]['text'][:12]}」")
    if cut_out:
        s = cut_out[-1]
        left = c["end"] - s["start"]
        (fails if left > 0.5 * (s["end"] - s["start"]) else warns).append(
            f"结尾切在半句里：「{s['text'][:12]}」，片子里只有 {max(left, 0):.1f} 秒")
    # 笑声
    secs = range(int(c["start"]), int(c["end"]) + 1)
    laughs = [(t, perception[t].get("laugh", 0.0)) for t in secs if t in perception]
    peak = max(laughs, key=lambda x: x[1]) if laughs else None
    hits = [t for t, p in laughs if p >= LAUGH_MARK]
    if not hits:
        warns.append("片子里没有检测到笑声")
    # 音画同步残差
    sync = None
    if float(v.get("tighten_cut_seconds") or 0) == 0 and e.get("sync_check", True):
        sync = _sync_residual(vpath, c, rows, cfg)
        if sync and abs(sync["median"]) > float(e.get("sync_max_seconds", 0.5)):
            fails.append(f"字幕和说话差 {sync['median']:+.2f} 秒")
    # 字幕重识别
    lines = (v.get("asr") or {}).get("lines") or []
    diff = [1 - difflib.SequenceMatcher(None, a, b).ratio() for _, a, b in lines if a]
    asr = v.get("asr") or {}
    return {
        "pass": not fails, "fails": fails, "warns": warns, "scan": scan,
        "laugh": {"peak": round(peak[1], 2) if peak else None,
                  "peak_at": round(peak[0] - c["start"], 1) if peak else None,
                  "last_at": round(max(hits) - c["start"], 1) if hits else None,
                  "tail_after_last": round(c["end"] - max(hits) - 1, 1) if hits else None},
        "sync": sync,
        "caption": {"sentences": asr.get("sentences"), "changed": asr.get("changed"), "dropped": asr.get("dropped"),
                    "disagreement": round(sum(diff) / len(diff), 2) if diff else None, "model": asr.get("model")},
    }


# ---------------------------------------------------------------- 模型评审

def _proxy_video(src: Path, out: Path, cfg: Dict[str, Any]) -> Path:
    """评审用的小视频：540 宽、10 帧、单声道 48 kbps，33 秒的片子 1～2 MB，请求体不会太大。"""
    e = cfg.get("clipeval", {})
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([media.ffmpeg(), "-v", "error", "-y", "-i", str(src),
                    "-vf", f"scale={int(e.get('proxy_width', 540))}:-2,fps={int(e.get('proxy_fps', 10))}",
                    "-c:v", "libx264", "-crf", "30", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ac", "1", "-b:a", "48k", str(out)], check=True)
    return out


def rubric(ctx: Dict[str, Any], hears_audio: bool) -> str:
    sc = "\n".join([
        "- humor 好笑：1 完全不好笑；4 只有直播间老粉才懂；6 有点意思但陌生人不会笑；8 陌生人大概率会笑；10 会想转发",
        "- complete 笑点完整：铺垫和笑点都在片子里；动作类笑点（受罚、模仿、操作翻车）要看到动作本身",
        "- hook 开头：前 3 秒能不能让刷到的人停下来",
        "- ending 结尾：笑点之后及时收尾，不拖沓，也没有把话切断",
        "- visual 画面：主体看得清、动作看得清（多人连麦时小格子是否太小）",
        "- title 标题：和片子内容一致，不夸大，人名和谁做了什么没有张冠李戴",
        "- caption 字幕：和实际说的话一致、出现时间对得上" + ("" if hears_audio else "（你听不到声音，填 null）"),
        "- sync 音画同步：嘴型、动作和声音对得上" + ("" if hears_audio else "（你听不到声音，填 null）"),
    ])
    lines = [
        "你是短视频平台的资深内容审核和剪辑总监。下面是一条从抖音直播里自动剪出来的竖屏搞笑切片。",
        "请完整看完，站在不认识这个主播的普通用户角度评测质量。严格按要求输出一个 JSON，不要输出别的。",
        "",
        f"主播：{ctx['anchor']}；片长 {ctx['duration']:.1f} 秒；标题：{ctx['title']}",
        f"剪辑方说的笑点（{ctx.get('payoff') or '未说明'}类）：{ctx.get('punchline') or '（无）'}。请核对它是否真的出现在片子里、是否好笑，不要因为剪辑方这么说就认可。",
    ]
    if not hears_audio:
        lines += [
            "",
            "注意：你只能看到画面，听不到声音。下面是片子里说的话（本地语音识别，时间是片内秒数）和检测到的笑声，用来代替声音：",
            *[f"  {t:5.1f} 秒：{x}" for t, x in ctx.get("lines", [])],
            "  笑声（概率 ≥ 0.3 的秒）：" + ("、".join(f"{t} 秒（{p:.2f}）" for t, p in ctx.get("laughs", [])) or "没有"),
        ]
    lines += [
        "",
        "评分（1～10 的整数）：",
        sc,
        "",
        "输出格式：",
        json.dumps({
            "summary": "一句话说片子里发生了什么",
            "heard": "听到的关键台词（逐字）" if hears_audio else None,
            "scores": {k: 7 for k, _ in SCORE_KEYS},
            "publishable": True,
            "issues": [{"type": "从下面选：" + "、".join(ISSUE_TYPES), "at": "第几秒（片内），可留空", "detail": "具体问题"}],
            "verdict": "一句话结论：能不能发、最该改哪一处",
        }, ensure_ascii=False, indent=1),
        "publishable：一个陌生用户刷到会不会看完并觉得值得，能发填 true。没有问题时 issues 给空列表。",
    ]
    return "\n".join(lines)


class ClipJudge:
    """OpenAI 兼容的对话接口：智谱（GLM-5.3-Flash 看视频）或阿里百炼（Qwen-Omni 全模态）。"""

    def __init__(self, cfg: Dict[str, Any], provider: str):
        from ..edit.judge import _load_env_file

        e = cfg.get("clipeval", {})
        self.p = dict(PROVIDERS[provider], **(e.get("providers", {}).get(provider) or {}))
        self.provider = provider
        env = {**_load_env_file(), **os.environ}
        self.key = env.get(self.p["key"], "").strip()
        self.model = self.p["model"]
        self.hears_audio = bool(self.p["hears_audio"])
        self.timeout = float(e.get("timeout", 300))
        self.retry_waits = [float(x) for x in e.get("retry_waits", [15, 45, 90])]
        self.base_dir = Path(".")

    def respond(self, request: Dict[str, Any]) -> str:
        if not self.key:
            raise RuntimeError(f"缺少 {self.p['key']}：在项目根目录的 .env 里写一行 {self.p['key']}=你的密钥")
        video = base64.b64encode((self.base_dir / request["video"]).read_bytes()).decode()
        if len(video) >= 10_000_000:
            raise RuntimeError(f"评审视频 base64 后 {len(video) / 1e6:.1f} MB，超过内嵌上限 10 MB")
        vid = {"url": self.p["video_prefix"] + video}
        if self.p.get("fps"):
            vid["fps"] = float(self.p["fps"])
        body = {"model": self.model, "messages": [{"role": "user", "content": [
            {"type": "text", "text": rubric(request["context"], self.hears_audio)},
            {"type": "video_url", "video_url": vid}]}]}
        body.update(self.p.get("extra") or {})
        if self.p["stream"]:
            body.update(stream=True, stream_options={"include_usage": True})
        req = urllib.request.Request(self.p["base"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     method="POST", headers={"Authorization": f"Bearer {self.key}",
                                                             "Content-Type": "application/json"})
        waits = list(self.retry_waits)
        while True:
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    text, usage = self._read(r)
                if not text:  # 记成失败，下次重跑会重发（记成"已收到"就会一直回放空结果）
                    raise RuntimeError(f"{self.provider} 返回空正文：{json.dumps(usage, ensure_ascii=False)}")
                return json.dumps({"text": text, "usage": usage, "seconds": round(time.time() - t0, 1)},
                                  ensure_ascii=False)
            except urllib.error.HTTPError as e:
                msg = e.read()[:300].decode("utf-8", "replace")
                if (e.code == 429 or e.code >= 500) and waits and '"1113"' not in msg:
                    wait = waits.pop(0)
                    print(f"[测评] HTTP {e.code}，{wait:.0f} 秒后重试", flush=True)
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"{self.provider} HTTP {e.code}: {msg}")

    def _read(self, r):
        if not self.p["stream"]:
            d = json.loads(r.read())
            return (d["choices"][0]["message"].get("content") or "").strip(), d.get("usage") or {}
        parts, usage = [], {}
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for ch in d.get("choices") or []:
                parts.append((ch.get("delta") or {}).get("content") or "")
        return "".join(parts).strip(), usage


def parse_verdict(text: str, hears_audio: bool) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text or "", re.S)
    obj = json.loads(m.group(0) if m else text)
    scores = {}
    for k, _ in SCORE_KEYS:
        v = (obj.get("scores") or {}).get(k)
        if (k in ("caption", "sync") and not hears_audio) or v is None:
            scores[k] = None
            continue
        scores[k] = max(1, min(10, int(round(float(v)))))
    pub = obj.get("publishable")
    if isinstance(pub, str):
        pub = pub.strip().lower() == "true"
    issues = []
    for it in obj.get("issues") or []:
        if isinstance(it, dict):
            t = str(it.get("type", "其他"))
            issues.append({"type": t if t in ISSUE_TYPES else "其他", "at": str(it.get("at") or ""),
                           "detail": str(it.get("detail") or "")[:200]})
    return {"summary": str(obj.get("summary") or "")[:200], "heard": obj.get("heard"), "scores": scores,
            "publishable": bool(pub), "issues": issues, "verdict": str(obj.get("verdict") or "")[:200]}


def model_review(c: Dict[str, Any], v: Dict[str, Any], vpath: Path, run: Path, anchor: str,
                 perception: Dict[int, Dict[str, Any]], cfg: Dict[str, Any], judge: ClipJudge,
                 ledger: Ledger) -> Dict[str, Any]:
    j = c.get("judge") or {}
    proxy = _proxy_video(vpath, run / "clipeval" / "proxy" / vpath.name, cfg)
    data = proxy.read_bytes()
    lines = [(float(t), new) for t, _, new in (v.get("asr") or {}).get("lines") or []]
    laughs = [(t - int(c["start"]), round(perception[t]["laugh"], 2)) for t in range(int(c["start"]), int(c["end"]) + 1)
              if t in perception and perception[t].get("laugh", 0.0) >= LAUGH_MARK]
    title = v.get("title")
    ctx = {"anchor": anchor, "duration": float(v.get("duration") or c["end"] - c["start"]),
           "title": " / ".join(title) if isinstance(title, list) else str(title or ""),
           "payoff": j.get("payoff"), "punchline": j.get("punchline") or j.get("key_quote"),
           "lines": lines, "laughs": laughs}
    req = {"task": "clip_eval", "rev": EVAL_REV, "provider": judge.provider, "model": judge.model,
           "video_sha256": hashlib.sha256(data).hexdigest(), "video": str(proxy.relative_to(run)),
           "context": ctx}
    judge.base_dir = run
    status, raw = ledger.call(req, judge.respond)
    if raw is None:
        return {"status": status, "error": (ledger.state.get(_key(req)) or {}).get("error")}
    resp = json.loads(raw)
    try:
        verdict = parse_verdict(resp["text"], judge.hears_audio)
    except (ValueError, TypeError, KeyError) as e:
        return {"status": "bad_output", "error": f"{type(e).__name__}: {e}", "raw": resp["text"][:500]}
    return dict(verdict, status=status, usage=resp.get("usage"), seconds=resp.get("seconds"),
                provider=judge.provider, model=judge.model, hears_audio=judge.hears_audio,
                proxy_mb=round(len(data) / 1e6, 2))


def _key(req: Dict[str, Any]) -> str:
    from ..core.ledger import request_key

    return request_key(req)


# ---------------------------------------------------------------- 性能、效率汇总

def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3:
        return None

    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            k = i
            while k + 1 < len(v) and v[order[k + 1]] == v[order[i]]:
                k += 1
            for m in range(i, k + 1):
                r[order[m]] = (i + k) / 2
            i = k + 1
        return r

    a, b = rank(xs), rank(ys)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return round(num / den, 2) if den else None


def performance(cands: List[Dict[str, Any]], clips: List[Dict[str, Any]]) -> Dict[str, Any]:
    status = Counter(c["status"] for c in cands)
    judged = [c for c in cands if (c.get("judge") or {}).get("funny_score") is not None]
    reviewed = [x for x in clips if (x.get("review") or {}).get("scores")]
    pairs = [((x["cand"].get("judge") or {}).get("funny_score"), x["review"]["scores"]["humor"]) for x in reviewed]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    return {
        "candidates": len(cands), "status": dict(status),
        "accept_rate": round(status.get("accepted", 0) / len(cands), 2) if cands else None,
        "judge_score_hist": dict(Counter(int((c.get("judge") or {})["funny_score"]) for c in judged)),
        "auto_pass_rate": round(sum(1 for x in clips if x["auto"]["pass"]) / len(clips), 2) if clips else None,
        "publishable_rate": round(sum(1 for x in reviewed if x["review"]["publishable"]) / len(reviewed), 2)
        if reviewed else None,
        "humor_pairs": pairs, "humor_spearman": _spearman([a for a, _ in pairs], [b for _, b in pairs]),
        "mean_scores": {k: round(statistics.mean(vals), 1) for k, _ in SCORE_KEYS
                        for vals in [[x["review"]["scores"][k] for x in reviewed if x["review"]["scores"][k] is not None]]
                        if vals},
        "issues": dict(Counter(i["type"] for x in reviewed for i in x["review"]["issues"])),
    }


def efficiency(run: Path, clips: List[Dict[str, Any]], eval_seconds: float) -> Dict[str, Any]:
    meta = json.loads((run / "run_meta.json").read_text(encoding="utf-8")) if (run / "run_meta.json").exists() else {}
    stages = read_jsonl(run / "stages.jsonl") if (run / "stages.jsonl").exists() else []
    by: Dict[str, List[float]] = {}
    for s in stages:
        by.setdefault(s["stage"], []).append(float(s["wall_ms"]) / 1000)
    rec, wall = meta.get("recorded_seconds"), meta.get("wall_seconds")
    ru = [x["review"].get("usage") or {} for x in clips if x.get("review", {}).get("status") == "received"]
    return {
        "run_wall_seconds": wall, "recorded_seconds": rec,
        "speed_x_realtime": round(rec / wall, 1) if rec and wall else None,
        "stages": {k: {"n": len(v), "mean_s": round(statistics.mean(v), 1), "max_s": round(max(v), 1),
                       "total_s": round(sum(v), 1)} for k, v in by.items()},
        "peak_rss_mb": meta.get("peak_rss_mb"), "model_usage": meta.get("model_usage"),
        "counters": meta.get("counters"),
        "eval_seconds": round(eval_seconds, 1),
        "eval_new_calls": len(ru),  # 只算这次新发出去的，账本回放的不算
        "eval_model_seconds": round(sum(x["review"].get("seconds") or 0 for x in clips
                                        if (x.get("review") or {}).get("status") == "received"), 1),
        "eval_tokens": {"prompt": sum(int(u.get("prompt_tokens") or 0) for u in ru),
                        "completion": sum(int(u.get("completion_tokens") or 0) for u in ru)},
    }


# ---------------------------------------------------------------- 入口和报告

def clipeval(run: Path, data: Path, cfg: Dict[str, Any], provider: Optional[str] = None, only=None,
             log=print) -> Dict[str, Any]:
    t0 = time.time()
    run, data = Path(run), Path(data)
    e = cfg.get("clipeval", {})
    provider = provider or e.get("judge", "auto")
    if provider == "auto":  # 有百炼密钥就用能听声音的 Qwen-Omni，否则退回只看画面的 GLM
        from ..edit.judge import _load_env_file

        provider = "qwen_omni" if ({**_load_env_file(), **os.environ}.get("DASHSCOPE_API_KEY") or "").strip() \
            else "glm_video"
    src = ReplaySource(data)
    rooms = {r.room_id: r for r in src.rooms}
    cands = read_jsonl(run / "candidates.jsonl")
    vsum = json.loads((run / "vertical" / "summary.json").read_text(encoding="utf-8")) \
        if (run / "vertical" / "summary.json").exists() else {}
    ledger = Ledger(Path(cfg["ledger"]["path"]), replay_only=bool(cfg["ledger"].get("replay_only")))
    judge = ClipJudge(cfg, provider) if provider != "none" else None
    clips = []
    for c in cands:
        v = vsum.get(c["cand_id"]) or (c.get("clip") or {}).get("vertical")
        if c["status"] != "accepted" or not v or (only and c["cand_id"] not in only):
            continue
        vpath = run / v["path"]
        if not vpath.exists():
            continue
        rows, perception = src.transcript(c["room_id"]), src.perception(c["room_id"])
        anchor = rooms[c["room_id"]].anchor
        item = {"cand_id": c["cand_id"], "anchor": anchor, "cand": c,
                "auto": auto_checks(c, v, vpath, rows, perception, cfg)}
        if judge:
            item["review"] = model_review(c, v, vpath, run, anchor, perception, cfg, judge, ledger)
        r = item.get("review") or {}
        log(f"[测评] {anchor} {c['cand_id']}：自动质检{'通过' if item['auto']['pass'] else '不通过'}"
            + (f"，评审{'能发' if r.get('publishable') else '不能发'}，好笑 {r['scores']['humor']}" if r.get("scores")
               else f"，评审 {r.get('status')} {r.get('error') or ''}" if judge else ""))
        clips.append(item)
    res = {"run": str(run), "dataset": str(data), "eval_rev": EVAL_REV, "judge": provider,
           "judge_model": judge.model if judge else None, "judge_hears_audio": judge.hears_audio if judge else None,
           "clips": clips, "performance": performance(cands, clips)}
    res["efficiency"] = efficiency(run, clips, time.time() - t0)
    out = run / "clipeval"
    out.mkdir(exist_ok=True)
    (out / "clipeval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(report(res), encoding="utf-8")
    log(f"[测评] 报告：{out / 'report.md'}")
    return res


def report(res: Dict[str, Any]) -> str:
    p, f = res["performance"], res["efficiency"]
    hears = res.get("judge_hears_audio")
    L = [f"# 成片测评：{Path(res['run']).name}", "",
         f"- 数据集：`{res['dataset']}`；评分表版本 `{res['eval_rev']}`",
         f"- 模型评审：{res['judge']}（{res.get('judge_model')}）" + (
             "，视频连同声音一起看" if hears else "，**只看画面、听不到声音**：声音靠文字稿和笑声时间线转述，字幕和音画同步两项不打分；"
             "判定和剪辑方案也是 GLM 出的，自己评自己会偏宽" if hears is False else "，未启用"),
         "- 模型给的分只适合同一批片子之间排序，不代表会不会火（同类项目的共同经验）；看可发布率和问题类型更有用。", "",
         "## 质量", "", "| 片子 | 时长 | 自动质检 | 能发 | " + " | ".join(n for _, n in SCORE_KEYS) + " | 结论 |",
         "|---|---|---|---|" + "---|" * len(SCORE_KEYS) + "---|"]
    for x in res["clips"]:
        a, r = x["auto"], x.get("review") or {}
        sc = r.get("scores") or {}
        L.append(f"| {x['anchor']} `{x['cand_id']}` | {a['scan']['duration']:.1f} 秒 | "
                 f"{'通过' if a['pass'] else '不通过'} | {('能' if r.get('publishable') else '不能') if sc else '—'} | "
                 + " | ".join("—" if sc.get(k) is None else str(sc[k]) for k, _ in SCORE_KEYS)
                 + f" | {r.get('verdict') or r.get('error') or ''} |")
    for x in res["clips"]:
        a, r = x["auto"], x.get("review") or {}
        L += ["", f"### {x['anchor']} `{x['cand_id']}`", ""]
        if r.get("summary"):
            L.append(f"- 内容：{r['summary']}")
        if r.get("heard"):
            L.append(f"- 听到：{r['heard']}")
        for s in a["fails"]:
            L.append(f"- 【不通过】{s}")
        for s in a["warns"]:
            L.append(f"- 【提醒】{s}")
        lg, sy, cp = a["laugh"], a["sync"], a["caption"]
        L.append(f"- 笑声：最高 {lg['peak']}（第 {lg['peak_at']} 秒），最后一次在第 {lg['last_at']} 秒，"
                 f"之后还有 {lg['tail_after_last']} 秒" if lg["peak"] is not None else "- 笑声：没有感知数据")
        L.append(f"- 音画同步：人说话比字幕晚 {sy['median']:+.2f} 秒（对上 {len(sy['offsets'])} 句）" if sy
                 else "- 音画同步：没测（没有对上的句子，或成片去过停顿）")
        if cp.get("sentences") is not None:
            L.append(f"- 字幕重识别（{cp.get('model')}）：{cp['sentences']} 句里改了 {cp['changed']} 句、去掉 {cp['dropped']} 句，"
                     f"改前改后平均差异 {cp['disagreement']}")
        sc = a["scan"]
        L.append(f"- 响度 {sc['lufs']} LUFS；黑屏 {sc['black_seconds']} 秒")
        for i in r.get("issues") or []:
            at = i["at"].strip()
            at = at + " 秒" if re.fullmatch(r"[\d.]+(\s*[-～~]\s*[\d.]+)?", at) else at
            L.append(f"- 评审指出（{i['type']}{'，' + at if at else ''}）：{i['detail']}")
        if r.get("status") and not r.get("scores"):
            L.append(f"- 评审没完成：{r.get('status')} {r.get('error') or ''}")
    L += ["", "## 性能", "",
          f"- 候选 {p['candidates']} 个：" + "、".join(f"{k} {v}" for k, v in p["status"].items())
          + f"；接受率 {p['accept_rate']}",
          f"- 判定给的好笑分分布：{p['judge_score_hist']}",
          f"- 自动质检通过率：{p['auto_pass_rate']}；模型评审可发布率：{p['publishable_rate']}",
          f"- 各项平均分：{p['mean_scores']}",
          f"- 问题类型：{p['issues'] or '无'}",
          f"- 判定好笑分 vs 评审好笑分：{p['humor_pairs']}，斯皮尔曼相关 {p['humor_spearman']}"
          + ("" if p["humor_spearman"] is not None else "（少于 3 段，不计算）"),
          "", "## 效率", "",
          f"- 整次运行 {f['run_wall_seconds']} 秒，录像 {f['recorded_seconds']} 秒，处理速度 {f['speed_x_realtime']} 倍实时",
          f"- 峰值内存：{f['peak_rss_mb'] or '（这次运行还没记录）'} MB；GLM 调用："
          + ("（这次运行还没记录）" if f["model_usage"] is None else str(f["model_usage"]) if f["model_usage"]
             else "没有新调用（全部从账本回放，或没用 GLM）"),
          f"- 运行计数：{f['counters']}",
          "", "| 阶段 | 次数 | 平均秒 | 最长秒 | 合计秒 |", "|---|---|---|---|---|"]
    for k, s in f["stages"].items():
        L.append(f"| {k} | {s['n']} | {s['mean_s']} | {s['max_s']} | {s['total_s']} |")
    L += ["", f"- 测评本身：{f['eval_seconds']} 秒；新发出的模型评审 {f['eval_new_calls']} 次、{f['eval_model_seconds']} 秒，"
              f"token 输入 {f['eval_tokens']['prompt']}、输出 {f['eval_tokens']['completion']}（账本回放的不算）"]
    return "\n".join(L) + "\n"
