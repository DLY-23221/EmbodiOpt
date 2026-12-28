"""Local HTML summary with the underlying sampling evidence for each tool call."""
import json
from html import escape

from as2_agent.skills.target82 import display_name

HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; style-src 'unsafe-inline'">
<title>AS2 · 本地任务报告</title>
<style>
body{font:16px/1.65 system-ui,sans-serif;background:#f0f4f6;color:#182c36;max-width:1140px;margin:32px auto;padding:0 18px}
h1{font-size:26px}h2{font-size:21px;margin:0}h3{font-size:16px;border-top:1px solid #e1e8ef;padding-top:14px}
small,a{color:#116464}article{background:white;margin:16px 0;padding:20px;border-radius:14px;overflow-wrap:anywhere}
p{white-space:pre-wrap}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));gap:14px}
figure{margin:0}figcaption{font-size:14px}img{width:100%;border-radius:8px;max-height:390px;object-fit:contain;background:#11242e}
em{color:#ad5200;font-style:normal}pre{overflow:auto;font-size:13px}
</style><h1>AS2 · 本地任务报告</h1>
<small>仅供本机查看　·　实机显示本机接收时间和本步经过秒数，离线显示文件秒数　·　绿色为检测结果，橙色为待复核候选</small>
"""
LABELS = dict(observe="观察", find="找物", patrol="巡检", simulate="跟随仿真",
              active_find="主动找物", active_patrol="自主巡检", active_approach="接近目标", photo="拍照",
              maps="地图查询", follow_preview="跟随预演", inspect_lab="实验室巡检", return_home="返回固定点",
              follow_described_person="监护跟随")


def labels(items):
    return "、".join(f"{escape(display_name(obj['label']))} {obj['confidence']:.0%}"
                    + (f" 约 {obj['range_m']:.2f} 米" if "range_m" in obj else "") for obj in items)


def render_turn(out, record):
    parts = ["<article>", f"<h2>{escape(record['command'])}</h2>",
             f"<small>{escape(record['source_label'])}　{escape(record['source'] or '')}</small>",
             f"<p>{escape(record['answer'])}</p>"]
    for step in record["steps"]:
        action, result = step["action"], step["result"]
        title = LABELS[action["tool"]]
        parts.append(f"<h3>{title}　{escape(action.get('target',''))}</h3>")
        if "details" not in result:
            if result.get("first_image"):
                parts.append(f'<a href="{escape(result["first_image"])}">查看首次确认画面</a><br>')
            if result.get("image"):
                src = escape(result["image"])
                parts.append(f'<a href="{src}"><img src="{src}" alt="现场照片"></a>')
            if result.get("chair_review"):
                review = result["chair_review"]
                src = escape(review["image"])
                parts.append(f'<figure><a href="{src}"><img src="{src}" alt="椅子雷达对照图"></a>'
                             f'<figcaption>第 {review["seq"]} 帧　左图为现场照片，右图绿线为视觉轮廓，'
                             '橙点为近表面候选，蓝点为其余双投影回波。仅用于复核。</figcaption></figure>')
            parts.append("<pre>"+escape(json.dumps(result, ensure_ascii=False, indent=2))+"</pre>")
            if "report" in result:
                title = "打开巡检报告" if action["tool"] == "inspect_lab" else "打开仿真回放"
                parts.append(f'<a href="{escape(result["report"])}">{title}</a>')
            for path in result.get("daily_csv",[]):
                parts.append(f'　<a href="{escape(path)}">每日巡检记录　{escape(path.split("/")[-1])}</a>')
            continue
        rows = json.loads((out / result["details"]).read_text())
        if result.get("error"):
            parts.append(f'<p><em>{escape(result["error"])}</em></p>')
        if result.get("scene"):
            parts.append(f'<p>视觉描述　{escape(result["scene"])}</p>')
        parts.append(f'<p>抽样 {len(rows)} 帧，命中 {result["hit_frames"]} 帧，'
                     f'检查到第 {result["last_s"]:g} 秒。 <a href="{result["details"]}">查看逐帧数据</a></p><section>')
        for row in rows:
            src = row["image"]
            if not src:
                continue
            parts.append(f'<figure><a href="{src}"><img loading="lazy" src="{src}" alt="检测截图"></a>'
                         f'<figcaption>{escape(row.get("received_at",""))}　{row["seconds"]:g} s　{labels(row["objects"]) or "未检出"}')
            if row["review"]:
                parts.append("<br><em>待复核　"+labels(row["review"])+"</em>")
            parts.append("</figcaption></figure>")
        parts.append("</section>")
    return "".join(parts)+"</article>"
