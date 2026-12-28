"""Self-contained local route overlays. No remote assets, JS execution of model output or uploads."""
import base64
from html import escape
import json

import cv2
import numpy as np

from as2_agent.mapping.navigation99 import CELL


def render(path, report, grid, lo):
    colors = np.array([[233, 240, 247], [70, 58, 46], [199, 188, 174]], np.uint8)
    raster = colors[np.where(grid == 0, 0, np.where(grid == 100, 1, 2)).T[::-1]]
    data = base64.b64encode(cv2.imencode(".png", raster)[1]).decode()
    summary = {k: report[k] for k in ("zone", "status", "profile", "training_cases", "validation_cases")}
    summary.update(width=grid.shape[0], height=grid.shape[1], lo=lo.tolist(), cell=CELL)
    summary.update(source=report.get("source"),parameters=report.get("parameters"),motion=report.get("motion"),
                   validation_gate=report.get("validation_gate"),rounds=report.get("rounds"))
    # The script receives numerical geometry and fixed enums only. Keep cloud prose in escaped text.
    payload = json.dumps(summary, allow_nan=False).replace("<", r"\u003c")
    fallback = ("本地对照使用固定候选参数，只在历史快照中比较。"
                if summary["motion"] else "本地按训练中改善的起点数排序，任何退化都不进入验证。")
    assessment = escape(report["proposal"].get("assessment",fallback))
    experiment = escape(report["proposal"].get("experiment",""))
    if experiment:
        assessment += "</p><strong>建议的后续实验</strong><p>" + experiment
    second = report.get("reflection")
    if second:
        assessment += "</p><strong>二次反思</strong><p>" + escape(second.get("assessment","未获得有效修正。"))
        if second.get("source")!="local":
            assessment += "</p><p>"+escape(second.get("experiment",""))
    page = PAGE.replace("@@MAP@@", data).replace("@@DATA@@", payload).replace("@@ASSESSMENT@@", assessment)
    path.write_text(page, encoding="utf-8")


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>笨笨 · 选路对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff3f6;color:#152b40;font:15px/1.65 system-ui,sans-serif}
main{max-width:1160px;padding:30px 20px;margin:auto}header{display:flex;align-items:center;justify-content:space-between}
h1{font-size:27px;margin:5px 0}strong,small{color:#146e68}small{font-weight:700;letter-spacing:.12em}
#status{border-radius:6px;background:#d6e8e9;padding:6px 12px;font-weight:600}
section,aside{background:white;border-radius:14px;padding:18px}article{display:grid;grid-template-columns:1.6fr 1fr;gap:16px;margin-top:20px}
svg{display:block;width:100%;height:clamp(300px,50vh,560px);background:#aebcc7;border-radius:8px}
nav{display:flex;gap:18px;flex-wrap:wrap;padding:0 0 12px}select{background:white;padding:8px;width:100%;font-size:15px;border:1px solid #abc;border-radius:6px;color:inherit;margin:4px 0 16px}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:9px 2px;border-bottom:1px solid #dae3ea}th:first-child,td:first-child{text-align:left}
p,footer{color:#50677a;margin:14px 0}footer{font-size:14px}.base{color:#a1470b}.alt{color:#00619d}
#case{font-size:18px;font-weight:650;margin-bottom:8px}input{accent-color:currentColor}
@media(max-width:760px){article{grid-template-columns:auto}header{display:block}#status{display:inline-block}}
</style><main>
<header><div><small>AS2 · 离线技能验证</small><h1 id="title"></h1></div><span id="status"></span></header>
<p id="summary"></p>
<section id="audit" hidden><strong>历史受阻复核</strong>
<table><thead><tr><th>状态</th><th>累计帧</th><th>连续段</th><th>运控 STOP</th></tr></thead>
<tbody id="reasons"></tbody></table>
<p id="margin"></p><div id="details"></div><div id="rounds"></div></section>
<article id="compare"><section>
<nav><label class="base"><input id="showBase" type="checkbox" checked> 橙色虚线 · 原路线</label>
<label class="alt"><input id="showAlt" type="checkbox" checked> 蓝色实线 · 候选路线</label>
<label id="obsToggle" hidden><input id="showObs" type="checkbox" checked> 红点 · 同帧占用与局部边界</label></nav>
<svg id="map" xmlns="http://www.w3.org/2000/svg" aria-label="原路线与候选路线叠加图">
<image id="bg" href="data:image/png;base64,@@MAP@@"/>
<g id="obstacles" fill="#ba3149" opacity=".78"></g>
<g fill="none" stroke-linejoin="round" stroke-linecap="round">
<polyline id="alt" stroke="#0076ba" stroke-width="5" vector-effect="non-scaling-stroke"/>
<polyline id="base" stroke="#c55411" stroke-width="3" stroke-dasharray="7 6" vector-effect="non-scaling-stroke"/></g>
<circle id="start" fill="#135443" stroke="white"/><circle id="end" fill="#782558" stroke="white"/></svg>
<footer>绿色为起点，紫色为终点。深色为占用，灰蓝色为未知，浅色为已知地面。可切换图层对照。</footer>
</section><aside>
<label>历史起点<select id="sample"></select></label>
<label>选路策略<select id="option"></select></label>
<div id="case"></div><table><thead><tr><th>对照指标</th><th class="base">原路线</th><th class="alt">候选</th></tr></thead>
<tbody id="metrics"></tbody></table><p id="note"></p>
</aside></article>
<section style="margin-top:16px"><strong id="source">选择依据</strong><p>@@ASSESSMENT@@</p></section>
<footer>选路对照使用 42 厘米包络。中心距取路线到非空闲格中心的最小距离。会议室选路只比较门外进场段。
未模拟后续障碍物移动、步态和定位漂移。模型文字仅供复核，不传入本机 Qwen 或运控。</footer>
</main><script>
const data=@@DATA@@, $=id=>document.getElementById(id);
const names={CUSTOM:'试验参数',RESET_COST:'仅撤销净空偏好改动',RESET_SMOOTH:'仅撤销平滑改动',KEEP:'保留原策略',MORE_SPACE:'偏向空旷区域',WIDER_BENDS:'扩大平滑范围',SPACE_AND_BENDS:'增加净空偏好并平滑',ADAPTIVE:'逐路线择优'};
const labels={KEEP:'保留原策略',IMPROVED:'有改善',UNCHANGED:'无变化',TRADEOFF:'指标有取舍',REGRESSION:'存在退化',UNVERIFIED:'无法验证',NO_GAIN:'验证未见改善',FOR_REVIEW:'可供人工复核'};
const rows=[...data.validation_cases,...data.training_cases];
$('title').textContent=data.zone+' · 选路对照';
$('status').textContent=(labels[data.status]||'数据不足')+' / 未应用';
$('source').textContent=data.source==='local'?'本地分析':'云端建议 · '+data.source;
$('summary').textContent='选定策略为「'+names[data.profile]+'」。训练 '+data.training_cases.length+' 次，已验证 '+data.validation_cases.length+' 次。';
if(data.motion){
 const m=data.motion,v=m.levels,p=data.parameters;
 $('summary').textContent=(p?'净空软代价 '+p.clearance_pct+'%，平滑标准差 '+p.sigma_cells+' 格。':'保留原方案。')+
     '同帧对照共 '+data.training_cases.length+' 个训练快照、'+data.validation_cases.length+' 个验证快照。';
 $('audit').hidden=false;
 $('obsToggle').hidden=false;
 for(const key of Object.keys(m.blocked)){
   const line=$('reasons').insertRow();
   for(const item of [key,m.blocked[key],m.episodes[key],m.missing_stop_logs?'—':(m.stops[key]||0)])
     line.insertCell().textContent=item;
 }
 $('margin').textContent='只复核转向和轨迹受阻帧。机身模型触格 '+((v.BODY_CELL||0)+(v.BODY_CENTER||0))+
   ' 帧，仅保护余量触格 '+(v.BUFFER||0)+' 帧，仅采样余量触格 '+(v.SAMPLING||0)+
   ' 帧，未复现 '+(v.CLEAR||0)+' 帧，证据不足 '+(v.UNVERIFIED||0)+' 帧。仅历史层接触 '+(m.sources.HISTORY_ONLY||0)+' 帧。';
 $('details').textContent='在仅保护余量触格的样本中，保留七成附加余量后，加密采样未再触格的有 '+m.sensitive70+
   ' 帧，其中 '+m.sensitive_wait+' 帧处于等待制动。局部边界和轨迹由日志重建，不能据此推断实际可减少的停车次数。';
 if(data.validation_gate==='NOT_RUN')$('summary').textContent+=' 未进入独立选路验证。';
 (data.rounds||[]).forEach((item,i)=>{
   const p=document.createElement('p'),v=item.parameters;
   p.textContent='第 '+(i+1)+' 轮 · 软代价 '+v.clearance_pct+'%，平滑 '+v.sigma_cells+' 格 · '+
     Object.entries(item.results).map(([k,n])=>labels[k]+' '+n).join(' / ');
   $('rounds').appendChild(p);
 });
}
$('bg').setAttribute('width',data.width);$('bg').setAttribute('height',data.height);
rows.forEach((r,i)=>$('sample').add(new Option((i<data.validation_cases.length?'验证':'训练')+' · '+r.run.slice(0,8)+(r.seq?' · 第 '+r.seq+' 帧':'')+(r.candidates.CUSTOM?' · '+labels[r.candidates.CUSTOM.comparison]:''),i)));
function xy(p){return [p[0]/data.cell-data.lo[0],data.height-p[1]/data.cell+data.lo[1]]}
function draw(){
 const r=rows[$('sample').selectedIndex],a=r.baseline,b=r.candidates[$('option').value];
 $('case').textContent=labels[b.comparison]+(b.selected?' · '+names[b.selected]:'');
 $('metrics').replaceChildren();
 for(const [k,label] of [['length_m','长度 (m)'],['turn_deg','累计转向 (°)'],['min_center_m','最小中心距 (m)'],['sweep42','全机身扫掠']]){
   const line=$('metrics').insertRow();line.insertCell().textContent=label;
   for(const v of [a,b])line.insertCell().textContent=k==='sweep42'?(v[k]?'通过':'未通过'):(v[k]??'—');
 }
 const reasons=[a.reason,b.reason];
 $('note').textContent=reasons.includes('PLAN_UNAVAILABLE')?'至少一条路线无法规划。':reasons.includes('LOCAL_SWEEP_UNVERIFIED')?'局部雷达边界扫掠未通过。':'累计转向包含起步对齐和终点朝向。';
 $('obstacles').replaceChildren();
 for(const point of r.obstacles||[]){
   const dot=document.createElementNS('http://www.w3.org/2000/svg','circle'),[x,y]=xy(point);
   dot.setAttribute('cx',x);dot.setAttribute('cy',y);dot.setAttribute('r',1.45);
   $('obstacles').appendChild(dot);
 }
 const points=[xy(r.start)];
 for(const [id,path] of [['base',a.xy],['alt',b.xy]]){
    const line=(path||[]).map(xy);points.push(...line);
    $(id).setAttribute('points',line.join(' '));
 }
 const x=points.map(p=>p[0]),y=points.map(p=>p[1]),w=Math.max(...x)-Math.min(...x)+80,h=Math.max(...y)-Math.min(...y)+80;
 $('map').setAttribute('viewBox',[Math.min(...x)-40,Math.min(...y)-40,w,h].join(' '));
 for(const [id,p] of [['start',points[0]],['end',points.length>1?points.at(-1):null]]){
    $(id).setAttribute('r',p?Math.max(w,h)/65:0);
    if(p){$(id).setAttribute('cx',p[0]);$(id).setAttribute('cy',p[1])}
 }
}
function change(){
 const namesHere=Object.keys(rows[$('sample').selectedIndex].candidates);
 $('option').replaceChildren(...namesHere.map(k=>new Option(names[k],k)));
 if(namesHere.includes(data.profile))$('option').value=data.profile;
 draw();
}
$('sample').onchange=change;$('option').onchange=draw;
$('showBase').onchange=e=>$('base').style.display=e.target.checked?'':'none';
$('showAlt').onchange=e=>$('alt').style.display=e.target.checked?'':'none';
$('showObs').onchange=e=>$('obstacles').style.display=e.target.checked?'':'none';
if(rows.length)change();else $('compare').style.display='none';
</script></html>"""
