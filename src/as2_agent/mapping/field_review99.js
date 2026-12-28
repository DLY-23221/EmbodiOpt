// Inlined by cleanup99.editor. Display coordinates are +X up and +Y left.
fieldView=(()=>{
 const f=D.field,[px,py,yaw]=f.pose,c=Math.cos(yaw),s=Math.sin(yaw);
 const counts=new Map(f.counts.map(([x,y,hits,floor])=>[[x,y].join(),[hits,floor]]));
 function project(points){
   return new Set(points.map(([x,y])=>[Math.round(px*20+x*c-y*s),Math.round(py*20+x*s+y*c)].join()))
 }
 const current=project(f.hits),ground=project(f.floor);
 const point=(x,y)=>[tx+z*(W+T-50*y),ty+z*(H+L-50*x)];
 const world=(x,y)=>[px+c*x-s*y,py+s*x+c*y];
 const direction=(x,y)=> (x>=0?'前':'后')+Math.abs(x*100).toFixed(0)+' cm · '+(y>=0?'左':'右')+Math.abs(y*100).toFixed(0)+' cm';
 const focusAt=([x,y],span=2.8)=>({x_m:x,y_m:y,width_m:span-1.2,length_m:span-1.2});
 const focus=focusAt([px,py],2.35);
 let pick=-1;
 const style=document.createElement('style');
 style.textContent=`
 #layers,#probe{display:flex;align-items:center;flex-wrap:wrap;gap:5px 15px;padding:6px 14px;background:#10202c}
 #layers label,#layers button,#slots button,#here{font-size:13px;margin:0}
 #layers label{align-items:center;cursor:pointer}#layers input{margin:0}
 #probe{min-height:46px;color:#d5e3ec;font-size:13px;border-bottom:1px solid #344653}
 #slots{display:grid;grid-template-columns:repeat(3,1fr);gap:5px;margin:10px 0}
 #slots button{padding:5px}#slots button[data-done=true]{border-color:#53c4af}
 #detail{min-height:64px;color:#d6e2ee}#layers i{border-radius:50%}
 #stationJump{padding:6px 10px;color:#e6eff5;background:#1d3040;border:1px solid #425a6b;border-radius:6px}
 aside{padding:14px}#panel{min-height:clamp(490px,58vh,820px)}#selectCell{width:100%;margin-top:6px}
 @media(min-width:931px){article{position:sticky;top:8px;align-self:start}#panel{height:calc(100vh - 300px)}}
 `;
 document.head.append(style);
 document.title='笨笨 · 现场占用核对';
 document.querySelector('h1').textContent='现场占用核对';
 document.querySelector('main>.row small:last-child').textContent='上方 +X　·　左侧 +Y　·　箭头为机头，虚线框为退路检查范围';
 $('rev').textContent='巡检底图 '+base.revision.slice(0,16)+'　/　'+f.run.slice(-8)+'　/　第 '+f.seq+' 帧';
 $('layers').innerHTML=`
 <button id="here">回到机身</button><select aria-label="巡检观察点" id="stationJump"><option value="">巡检观察点</option></select>
 <label><input type="checkbox" id="rear" checked><i style="--c:#ff47bd"></i>退路占用</label>
 <label><input type="checkbox" id="route" checked>行走轨迹</label>
 <label><input type="checkbox" id="coarse">5 cm 规划格</label>
 <label><input type="checkbox" id="edge" checked><i style="--c:#df7000"></i>局部边界</label>
 <label><input type="checkbox" id="lidar" checked><i style="--c:#a81427"></i>当帧占用</label>
 <label><input type="checkbox" id="floorHits"><i style="--c:#128ec4"></i>当帧地面</label>`;
 $('field').innerHTML=`
 <div class="row"><h2 id="heading"></h2><strong id="frame"></strong></div>
 <p id="caption"></p><div id="slots"></div><p id="detail"></p>
 <button id="selectCell" hidden>选择该格内的占用细格</button>
 <p>每格按整趟任务的估计位姿统计。同一格可同时有地面和占用记录。无回波或有地面记录都不能证明上方没有障碍。请现场核实。</p><hr>`;
 $('heading').textContent='退路内 '+f.rear.length+' 格占用';
 $('frame').textContent='第 '+f.seq+' 帧';
 $('caption').textContent=(f.station||'')+' · '+(f.phase==='TURN_BLOCKED'?'转向受阻':f.phase)+' · '+f.seconds+' 秒';
 $('detail').textContent='点编号放大到对应位置。紫红框表示底图占用，编号按离机身由近到远排列。';
 $('probe').textContent='移动鼠标或点按地图，查看规划格、机身相对位置和整趟雷达记录。';
 $('range').value=0;
 $('here').onclick=()=>{pick=-1;$('selectCell').hidden=true;$('detail').textContent='点编号查看格内的占用来源。';fit(focus);choose('pan')};
 for(const [name,pose] of Object.entries(f.stations)){
   $('stationJump').add(new Option(name,name))
 }
 $('stationJump').onchange=e=>{let p=f.stations[e.target.value];if(p){fit(focusAt(p,4));choose('pan')}e.target.value=''};
 for(const el of $('layers').querySelectorAll('input'))el.onchange=draw;
 // A planning cell can touch up to 16 fine cells. Recompute its state as
 // the user paints. Outside the recorded grid counts as unknown.
 function state(x,y){
   let unknown=false,n=0;
   for(let i=Math.floor((50*x-25)/20)-L;i<=Math.floor((50*x+24)/20)-L;i++)
   for(let j=Math.floor((50*y-25)/20)-T;j<=Math.floor((50*y+24)/20)-T;j++){
     if(i<0||j<0||i>=H||j>=W){unknown=true;continue}
     let id=i*W+j;
     if(labels[id]===0)unknown=true;
     else if(labels[id]<8&&(original||!selected.has(id)))n++
   }
   return n|| (unknown?-1:0)
 }
 const desc=n=>n>0?'占用 · '+n+' 个细格':n<0?'未知':'已知地面';
 function evidence(x,y){
   const [a,b]=counts.get([x,y].join())||[0,0];
   const key=[x,y].join();
   const now=current.has(key)?'当帧有占用':ground.has(key)?'当帧有地面记录':'当帧无占用或地面记录';
   return now+'。整趟占用 '+a+' 帧 · 地面 '+b+' 帧'
 }
 function inspect(i,j){
   if(i<0||i>=W||j<0||j>=H)return;
   let X=(H-j-.5+L)*.02,Y=(W-i-.5+T)*.02,x=Math.round(X*20),y=Math.round(Y*20);
   const dx=X-px,dy=Y-py;
   $('probe').textContent=direction(c*dx+s*dy,-s*dx+c*dy)+(selected.size&&!original?'　预览':'　')+'规划格 '+desc(state(x,y))+'　'+evidence(x,y)
 }
 for(const [index,a] of f.rear.entries()){
   let btn=document.createElement('button');btn.textContent='格 '+(index+1);
   btn.onclick=()=>{
     pick=index;$('rear').checked=true;$('selectCell').hidden=false;
     fit(focusAt(a.xy.map(v=>v*.05),1.25));choose('pan')
   };
   $('slots').append(btn)
 }
 $('selectCell').onclick=()=>{
   if(pick<0||down||original)return;
   const ids=f.rear[pick].ids.filter(id=>!selected.has(id));
   if(ids.some(id=>!masked(id))){
     $('msg').textContent='该格含尚未允许的类别。请核实后勾选对应类别，或用画笔只选部分细格。';
     $('detail').textContent='请先核实并勾选允许选择的占用类别。';return
   }
   if(!ids.length)return;
   for(const id of ids)paint(id,true);
   history.push({ids,undo:false});summary(true);draw()
 };
 function label(text,x,y,color='#fff'){
   ctx.fillStyle=color;ctx.strokeStyle='#082139';ctx.lineWidth=3;ctx.lineJoin='round';
   ctx.strokeText(text,x,y);ctx.fillText(text,x,y)
 }
 function drawField(){
   ctx.save();ctx.font='bold 12px system-ui';ctx.textAlign='center';ctx.textBaseline='middle';
   const u=50*z;
   if($('coarse').checked&&z>=2){
     let step=z*2.5;
     for(let x=Math.floor((H+L+(ty-h)/z)/2.5);x<=Math.ceil((H+L+ty/z)/2.5);x++)
     for(let y=Math.floor((W+T+(tx-w)/z)/2.5);y<=Math.ceil((W+T+tx/z)/2.5);y++){
       let n=state(x,y);if(n<=0)continue;
       const [i,j]=point(x*.05,y*.05);ctx.strokeStyle='#9e251b';ctx.fillStyle='#d842393d';ctx.lineWidth=1;
       ctx.fillRect(i-step/2,j-step/2,step,step);ctx.strokeRect(i-step/2,j-step/2,step,step)
     }
   }
   if($('route').checked){
     ctx.beginPath();for(let p of f.trail)ctx.lineTo(...point(...p));
     ctx.lineWidth=2;ctx.strokeStyle='#1968b6b0';ctx.stroke()
   }
   for(let [name,p] of Object.entries(f.stations)){
     if(z<2&&(name.endsWith('-L')||name.endsWith('-R')))continue;
     const [i,j]=point(...p);ctx.fillStyle='#1361b5';ctx.beginPath();ctx.arc(i,j,4,0,7);ctx.fill();
     label(name,i,j-15)
   }
   ctx.save();ctx.translate(...point(px,py));ctx.rotate(-Math.PI/2-yaw);
   function dots(group,scale,color,size){
     ctx.fillStyle=color;
     for(const [x,y] of group)ctx.fillRect(u*x*scale-size/2,-u*y*scale-size/2,size,size)
   }
   if($('floorHits').checked)dots(f.floor,.05,'#128ec4aa',Math.max(1,z*.6));
   if($('edge').checked)dots(f.edges,1,'#df7000',Math.max(2,z*.7));
   if($('lidar').checked)dots(f.hits,.05,'#a81427',Math.max(3,z));
   const [l,b]=f.half;
   ctx.fillStyle='#0065ce20';ctx.strokeStyle='#005699';ctx.lineWidth=2;
   ctx.fillRect(-l*u,-b*u,2*l*u,2*b*u);ctx.strokeRect(-l*u,-b*u,2*l*u,2*b*u);
   ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(.34*u,0);ctx.lineTo(.26*u,-.05*u);ctx.moveTo(.34*u,0);ctx.lineTo(.26*u,.05*u);ctx.stroke();
   ctx.fillStyle='#005699';ctx.beginPath();ctx.arc(0,0,4,0,7);ctx.fill();
   ctx.setLineDash([5,4]);ctx.strokeStyle='#812262';ctx.strokeRect(-.75*u,-.29*u,.40*u,.58*u);
   ctx.restore();
   if(z>3)label('前',...point(...world(.46,0)));
   for(const [i,a] of f.rear.entries()){
     const [x,y]=point(a.xy[0]*.05,a.xy[1]*.05),n=state(...a.xy),btn=$('slots').children[i];
     btn.setAttribute('aria-pressed',pick===i);btn.dataset.done=n<=0;
     if(i===pick){
       $('detail').textContent='格 '+(i+1)+'　'+direction(...a.body)+'。'+(selected.size&&!original?'预览':'')+'规划格'+desc(n)+'。'+evidence(...a.xy)+'。';
       $('selectCell').disabled=original||n<=0||!!down;
     }
     if(!$('rear').checked)continue;
     let d=2.5*z;
     ctx.lineWidth=i===pick?3:1.5;ctx.strokeStyle=i===pick?'#0057d6':n>0?'#bf006c':'#007768';
     ctx.strokeRect(x-d/2,y-d/2,d,d);
     if(i===pick){
       ctx.fillStyle='#5a0acc87';
       for(const id of a.ids)if(original||!selected.has(id))ctx.fillRect(tx+(W-1-id%W)*z,ty+(H-1-Math.floor(id/W))*z,z,z)
     }
     if(z>=4){ctx.font='bold '+Math.min(12,Math.floor(2*z))+'px system-ui';label(i+1,x,y,n>0?'#fff':'#79ffcf')}
   }
   ctx.restore()
 }
 return {focus,draw:drawField,inspect}
})();
