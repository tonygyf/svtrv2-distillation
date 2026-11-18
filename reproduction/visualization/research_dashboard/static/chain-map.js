/* Interactive assembly drawing shared by both SVTR research views. */
(() => {
  const main = document.querySelector('main');
  const archive = document.createElement('details');
  archive.innerHTML = '<summary>展开原实验记录、完整指标与历史图解</summary>';
  const legacy = document.createElement('iframe');
  legacy.title = '原实验记录';
  legacy.className = 'am-history';
  archive.append(legacy);
  archive.addEventListener('toggle', () => {
    if (!archive.open) { legacy.removeAttribute('src'); return; }
    const page = lane === 1 ? 'module_replacement' : 'fused_necks_current';
    legacy.src = '/research/static/' + page + '.html?embed=1';
  });
  const root = document.createElement('section');
  root.className = 'assembly';
  const oof = document.createElement('details');
  oof.className = 'am-oof';
  oof.innerHTML = '<summary>五折验证结果 · 45 / 45 次完成</summary>';
  const oofFrame = document.createElement('iframe');
  oofFrame.className = 'am-history';
  oofFrame.title = 'TextZoom 五折验证结果';
  oof.append(oofFrame);
  oof.addEventListener('toggle', () => {
    if (oof.open) oofFrame.src = '/research/static/oof-summary.html';
    else oofFrame.removeAttribute('src');
  });
  main.append(oof, root, archive);
  root.innerHTML = `<header><div class="am-heading"><small>SVTRv2 TINY　/　模型装配图</small><h1>从文字图像到识别结果</h1>
  <nav><button data-route="0">① TextZoom · 课程与加装</button><button data-route="1">② 原模型 · 部件替换</button></nav></div>
  <div class="am-tracker">
  <aside class="am-overall" aria-label="整体研究进度">
    <small>全线进度 · 双路识别头</small>
    <div class="am-progress-summary"><strong>—</strong><span>距 Dev 目标</span></div>
    <div class="am-research-score">等待三种子结果</div>
  </aside>
  <aside class="am-overall am-proof"><small>论文证据</small><strong class="am-evidence-title">—</strong><div class="am-estimate"></div>
  </aside>
  <aside class="am-overall am-parts"><small>部件替换</small><strong class="am-parts-total">—</strong><div class="am-parts-note"></div>
  </aside>
  <aside class="am-progress" aria-label="本阶段剩余工作" title="按已排定的三个种子、测试与汇总估算。训练步数占90%，测试占9%，汇总占1%。">
    <small>本阶段进度</small><div class="am-progress-summary"><strong>—</strong><span>读取中…</span></div>
    <progress max="100" aria-label="本阶段已完成工作量"></progress>
    <div class="am-eta">预计结束时间待更新</div>
  </aside></div></header>
  <div class="am-tools"><label>实验 <select aria-label="选择实验"></select></label><label><input type="checkbox" data-history> 显示旧实验</label><button data-layout-reset>复位布局</button></div>
  <div class="am-legend"><i></i> 原有部件 <i></i> 结构改动 <i></i> 训练支路　 ·　从左到右读取，拖动部件微调位置</div>
  <div class="am-scroll"><svg viewBox="0 0 1180 355" aria-label="从左向右的识别链路。拖动部件微调位置，点按查看说明"></svg></div>
  <div class="am-info" aria-live="polite"><b></b><span></span><button data-rename>编辑部件名称</button></div>
  <div class="am-result" aria-live="polite"></div><p class="am-verdict"></p>`;
  const sel=root.querySelector('select'), svg=root.querySelector('svg');
  const colors={base:['#c6d5da','#77939f','#4a6877'],mod:['#95e6da','#319f9a','#146a70'],train:['#ffdaa0','#d9a45b','#956136']};
  const ns='http://www.w3.org/2000/svg';
  function shape(parent,tag,attrs,content) {
    const element=document.createElementNS(ns,tag);
    for(const [key,value] of Object.entries(attrs)) element.setAttribute(key,value);
    if(content!==undefined) element.textContent=content;
    parent.append(element);return element;
  }
  const catalog={
    input:['MSR 输入','按原始宽高比分组缩放，真实 LR 是主输入。','screen'],
    stem:['卷积 Stem','图像先经卷积与 BN，成为二维特征。','roller'],
    stage0:['Stage 0','三个局部卷积块，随后过渡到 128 通道。','stack'],
    early:['早层适配','接在 Stage 0 的输出，后续编码器接收修改后的特征。','fan'],
    stage1:['Stage 1','先进行局部混合，再进入全局注意力。','stack'],
    stage2:['Stage 2','三层全局注意力块，输出交给识别头。','stack'],
    width:['RCTC 宽度交互','各行独立沿文字宽度交互，再做高度聚合。','roller'],
    neck:['末端 SAFM','按通道分尺度池化、过滤并调制编码器特征。','fan'],
    lsk:['LSK 空间选择','在不同感受野间进行空间选择，输出仍是二维特征。','gear'],
    fusion:['跨尺度融合','从 Stage 0 引入浅层特征，与末端深层特征融合。','roller'],
    head:['RCTC 高度聚合','沿高度加权汇聚，得到每个时间步的向量。','funnel'],
    slots:['字符时间槽','相邻向量间插入中点，T 个位置变为 2T−1 个。学习版另用特征差预测中点残差。','roller'],
    fc:['分类与折叠','逐位置分类，贪心解码先合并连续重复，再删除 blank。','screen'],
    course:['辅助视图','真实 LR 主路全程存在，第二次前向共享同一个学生。Reverse 的辅助质量依次为 LR、MR、HR。','roller'],
    sgm:['SGM 监督','解码器入口的二维特征同时送入训练期语义辅助头。','gear'],
    loss:['联合损失','训练时，RCTC 的逐帧输出与真值计算 CTC，SGM 计算辅助损失。启用 KD 的组另加入教师目标。贪心折叠只用于识别。','gear'],
    teacher:['教师监督','冻结教师提供额外训练目标。学生部署时使用 LR。','stack'],
    aux:['辅助目标','该组变化位于训练监督或损失侧。详细公式见原实验记录。','gear'],
    stochastic:['DropPath','位于编码块残差支路。两次训练前向可采到不同路径。','gear'],
    replace:['首块 norm1','首个局部块内部，mixer 残差相加后先过 norm1，再进入 FFN。','gear'],
    glyph:['字形模块','字符形状辅助插在编码器与识别头之间。','fan'],
    augment:['增强分配','改变训练图像或增强的分配规则，随后送入共享编码器。','roller']
  };
  const presets=['主线·双路门控识别头','主线·双路横向采样','主线·可学习时间槽','主线·时间槽中点','SAFM＋LSK空间选择＋Reverse','官方单LR基线','替换线·首层DyT','替换线·首层仿射','替换线·方向卷积','替换线·局部卷积重置'];
  let lane=new URLSearchParams(location.search).get('direction')==='replacement'?1:0, name, selected, runs=[], layouts={}, nodes=[], edges=[], timer=0;
  const key='svtr-assembly-layout-v2';
  try{layouts=JSON.parse(localStorage.getItem(key))||{}}catch{}
  function persist(){try{localStorage.setItem(key,JSON.stringify(layouts))}catch{}}
  function layout(){return layouts[name] ||= {}}
  function groupName(s){return s.split('|')[0].replace(/\s*(?:·\s*)?s\d+(?:-\d+)?\s*$/,'').trim()}
  function isReplace(s){return /替换|功能拆解/.test(s)}
  function describe(n) {
    const re=p=>p.test(n), control=re(/对照|固定|仿射/);
    const slot=re(/时间槽/),boundary=re(/字符分隔|无分隔/), retained=slot||boundary||re(/SAFM[＋+]LSK|末端SAFM|早层SAFM[＋+]/);
    const norm=re(/首层|首块归一化/), replace=isReplace(n);
    const items=['input','stem','stage0'];
    if(re(/早层/))items.push('early');
    items.push('stage1','stage2');
    if(retained||re(/SAFM|等参数局部卷积|128通道等参数/))items.push('neck');
    if(retained||re(/LSK/))items.push('lsk');
    if(re(/跨尺度|频率|简单跨尺度/))items.push('fusion');
    if(re(/规范字形/)&&!re(/仅规范字形/))items.push('glyph');
    items.push('width','head');if(slot||re(/双路识别头局部混合|双路门控识别头/))items.push('slots');items.push('fc');
    const side=['sgm','loss'];
    const lateNorm=re(/Stage2 渐进 DyT/), strip=re(/RCTC 宽度条带卷积/);
    if(re(/Reverse|Order-|Domain-.*[LH]|StageAux|HMH|End-|AQ-|DualLR|Consistency|反向|早层|跨尺度.*Reverse/)||retained)side.push('course');
    const heightQuery=re(/识别头按列自适应聚合|识别头位置对照/);
    const countHead=re(/双路字符计数|双LR字符计数/);
    const localHead=re(/双路识别头局部混合|双路门控识别头/);
    if(replace&&!heightQuery&&!countHead&&!localHead&&!strip)side.push('replace');
    if(countHead)side.push('course','aux');
    if(localHead)side.push('course');
    if(re(/DPDefault|DPZero|Consistency/))side.push('stochastic');
    if(re(/KD-|E3B|Aligned-(Cap|Full)|Moment-|Norm-Reverse|Select-|KDLTR|StageAux-S2|Domain-.*K/))side.push('teacher');
    if(re(/Stage5|Domain-A|AQ-/))side.push('augment');
    if(re(/DCTC|边缘|Stage2(?! 渐进 DyT)|Consistency|仅规范字形/)||boundary&&!control)side.push('aux');
    const labels={};
    if(localHead)labels.slots=re(/门控/)?'五位置门控':'相邻位置卷积';
    const wide=re(/双路横向采样/);
    if(wide){labels.input='MSR → 横向 1.5×';side.push('course');}
    if(countHead)labels.aux='字符计数监督';
    if(heightQuery)labels.head=re(/位置对照/)?'位置感知聚合':'按列内容聚合';
    if(strip)labels.width='RCTC 条带卷积';
    if(replace)labels.replace=lateNorm?'Stage 2 · DyT':re(/渐进换门控FFN/)?'FFN → ConvGLU':re(/渐进换方向卷积/)?'mixer → 方向卷积':re(/首块归一化/)?'norm1 → 渐进 DyT':re(/方向卷积|局部卷积重置/)?(re(/方向/)?'mixer → 方向卷积':'mixer 卷积重置'):norm?(re(/DyT/)?'norm1 → DyT':'norm1 → 仿射'):(re(/ConvGLU/)?'FFN → ConvGLU':'FFN 重置');
    if(items.includes('neck')&&!retained&&re(/卷积/))labels.neck='局部卷积';
    if(re(/全局/))labels.lsk='全局选择对照';
    if(re(/早层普通/))labels.early='早层卷积';
    if(slot)labels.slots=re(/可学习/)?'可学习时间槽':'固定中点';
    if(boundary&&!control)labels.aux='合成分隔头';
    if(side.includes('course'))labels.course=retained||re(/Reverse|反向/)?'Reverse 辅路':re(/DualLR|Domain-L|Consistency/)?'双 LR 前向':'辅助视图';
    if(/汇总|固定Last对比/.test(n))return {items:['input','stem','stage0','stage1','stage2','width','head','fc'],side:['sgm','loss'],labels:{},norm:false};
    if(localHead)labels.course='配对 HR 辅路';
    if(wide)labels.course='配对 HR 辅路';
    if(countHead)labels.course=re(/双LR/)?'同图第二次前向':'配对 HR 辅路';
    return {items,side,labels,norm,heightQuery,countHead,wide,lateNorm,strip};
  }
  function machine(g,type,tone) {
    const [light,mid,dark]=colors[tone], line=(d,c,w)=>shape(g,'path',{d,fill:'none',stroke:c,'stroke-width':w,'stroke-linecap':'round'});
    const poly=(points,fill)=>shape(g,'polygon',{points,fill,stroke:dark,'stroke-width':1});
    const circle=(cx,cy,r,fill)=>shape(g,'circle',{cx,cy,r,fill});
    poly('-35,13 -14,1 38,12 17,26',light);poly('-35,13 17,26 17,32 -35,20',mid);poly('17,26 38,12 38,19 17,32',dark);
    if(type==='stack'||type==='fan'){
      for(let i=0;i<(type==='stack'?4:6);i++){const x=-25+i*(type==='stack'?11:8);poly(`${x},10 ${x},-19 ${x+15},-29 ${x+15},0`,light);poly(`${x+15},-29 ${x+19},-27 ${x+19},2 ${x+15},0`,dark);line(`M${x+3},2 l8,-5 m-8,-2 l8,-5`,mid,2);}
    } else if(type==='gear'){
      const points=Array.from({length:48},(_,i)=>{const r=i%4===0||i%4===3?18:23,a=i*Math.PI/24;return [r*Math.cos(a),-4+r*Math.sin(a)].join(',')}).join(' ');
      poly(points,dark).setAttribute('transform','translate(5,-3)');poly(points,mid);circle(0,-4,12,light);circle(0,-4,6,dark);
    } else if(type==='roller'){
      for(let i=0;i<3;i++){const x=-21+15*i;line(`M${x},7 l17,-21`,dark,13);line(`M${x-2},4 l15,-19`,light,8);circle(x,6,4,mid);}
    } else if(type==='funnel'){
      poly('-30,-18 -8,-29 31,-17 11,-5',light);poly('-30,-18 11,-5 6,12 -4,15',mid);poly('11,-5 31,-17 12,12 6,12',dark);
    } else {
      poly('-26,-16 23,-11 23,12 -26,7',dark);poly('-26,-16 -18,-23 30,-18 23,-11',light);
      shape(g,'text',{x:-2,y:3,'text-anchor':'middle',fill:'white','font-size':12,'font-weight':700},type==='screen'?'CAT':'');
    }
  }
  function draw(){
    const p=describe(name);svg.replaceChildren();nodes=[];edges=[];
    const defs=shape(svg,'defs',{});const pat=shape(defs,'pattern',{id:'dots',width:16,height:16,patternUnits:'userSpaceOnUse'});shape(pat,'circle',{cx:2,cy:2,r:1,fill:'#dce7e8'});
    shape(svg,'rect',{width:1180,height:355,fill:'url(#dots)'});
    const layer=shape(svg,'g',{}), parts=shape(svg,'g',{});
    function add(id,x,y) {
      const [label,info,type]=catalog[id],tone=p.side.includes(id)?(id==='replace'?'mod':'train'):(['early','neck','lsk','fusion','glyph','slots'].includes(id)||id==='head'&&p.heightQuery||id==='input'&&p.wide||id==='width'&&p.strip)?'mod':'base';
      const prefs=layout()[id]||{},g=shape(parts,'g',{tabindex:0,role:'button','aria-label':prefs.label||p.labels[id]||label,'data-part':id});
      shape(g,'rect',{x:-45,y:-35,width:90,height:91,rx:12,fill:'transparent'});machine(g,type,tone);
      const title=shape(g,'text',{x:0,y:50,'text-anchor':'middle',fill:'#253f4a','font-size':13,'font-weight':650},prefs.label||p.labels[id]||label);
      const node={id,g,title,x,y,dx:prefs.dx||0,dy:prefs.dy||0,info,label:p.labels[id]||label};nodes.push(node);
      g.onpointerdown=e=>startDrag(e,node);
      g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(node)}};
      return node;
    }
    function connect(a,b,dash=false){edges.push({a,b,dash,line:shape(layer,'path',{fill:'none',stroke:dash?'#bd9255':'#779b9e','stroke-width':dash?2:5,'stroke-dasharray':dash?'5 5':'none'})})}
    p.items.forEach((id,i)=>{add(id,65+i*1048/(p.items.length-1),177);if(i)connect(p.items[i-1],id)});
    const upper={course:70,augment:227,replace:p.lateNorm?625:315,stochastic:480,teacher:900};
    for(const id of p.side){
      add(id,upper[id]??(id==='sgm'?780:id==='loss'?1080:920),id in upper?55:287);
      if(id==='replace'||id==='stochastic')connect(id,id==='replace'&&p.lateNorm?'stage2':'stage0',id!=='replace');
      else if(id==='course'||id==='augment')connect(id,'input',true);
      else if(id==='teacher')connect('teacher','loss',true);
      else if(id==='loss'){connect('fc','loss',true);connect('sgm','loss',true);}
      else connect(id==='aux'&&/双路字符计数|双LR字符计数|DCTC|Consistency/.test(name)?'fc':p.items[p.items.indexOf('width')-1],id,true);
    }
    if(p.items.includes('fusion'))connect(p.items.includes('early')?'early':'stage0','fusion',false);
    position();select(nodes.find(x=>x.id===(p.side.includes('replace')?'replace':p.countHead?'aux':p.strip?'width':p.heightQuery?'head':p.items.includes('slots')?'slots':p.items.includes('lsk')?'lsk':'input')));
  }
  function position(){
    const loc=id=>nodes.find(n=>n.id===id);
    for(const n of nodes)n.g.setAttribute('transform',`translate(${n.x+n.dx} ${n.y+n.dy})`);
    for(const e of edges){const a=loc(e.a),b=loc(e.b),x=a.x+a.dx,y=a.y+a.dy,X=b.x+b.dx,Y=b.y+b.dy;
      e.line.setAttribute('d',e.b==='fusion'&&['stage0','early'].includes(e.a)?`M${x} ${y} Q${(x+X)/2} ${y-140} ${X} ${Y}`:`M${x} ${y} L${X} ${Y}`);
    }
  }
  function select(n){
    selected=n;for(const o of nodes)o.title.setAttribute('text-decoration',o===n?'underline':'none');
    root.querySelector('.am-info b').textContent=n.title.textContent;
    let info=n.info;
    if(n.id==='replace'&&!/首层|首块归一化/.test(name))info='在 Stage 0 第一个局部块内，仅替换 norm1 后的 FFN。原 mixer 和两处残差仍保留。';
    if(n.id==='replace'&&/Stage2 渐进 DyT/.test(name))info='只换 Stage 2 第一个全局块的 norm1，先测纯替换，微调前 780 步逐渐切到 DyT。';
    if(n.id==='width'&&/RCTC 宽度条带卷积/.test(name))info='Stage 2 输出后的 RCTC 宽度交互，注意力换成 3／7／11 核的多尺度条带卷积，高度聚合与字符分类保持原结构。';
    if(n.id==='replace'&&/首块归一化/.test(name))info='Stage 0 首个局部块的 norm1，前 780 步由原 LayerNorm 平滑切到纯 DyT。';
    if(n.id==='replace'&&/方向卷积|局部卷积重置/.test(name))info='Stage 0 第一个局部块内，仅替换 mixer 的第一层卷积。另一层局部卷积、norm1 和 FFN 保留。';
    if(n.id==='head'&&/替换线·识别头/.test(name))info='保留宽度注意力、原字符查询和分类器。在沿高度打分的位置加入零初始化的按列调整。候选读取列内容，对照只读取列位置。';
    if(n.id==='aux'&&/双路字符计数|双LR字符计数/.test(name))info='训练时从 RCTC 聚合后的字符序列读出每个字符是否出现和是否重复，两路共享同一个头。';
    if(n.id==='input'&&/双路横向采样/.test(name))info='官方 MSR 之后仅沿宽度插值 1.5 倍，进入原编码器。真实 LR 和配对 HR 都使用这一规则，推理只使用 LR。';
    if(n.id==='course'&&n.label!=='Reverse 辅路')info='共享学生分别处理主 LR 和该实验的辅助视图，再合并监督损失。';
    if(n.id==='lsk'&&/全局/.test(name))info='对照组在全图共享选择权重。';
    if(n.id==='early'&&/普通/.test(name))info='在 Stage 0 输出加普通卷积适配器。';
    if(n.id==='neck'&&/卷积/.test(n.label))info='同位置使用卷积 Neck 作为容量对照。';
    if(n.id==='slots'&&/双路门控识别头/.test(name))info='高度聚合后，用五位置时序卷积和逐通道门控补充邻域特征，再进入原字符分类器。';
    if(n.id==='slots'&&/双路识别头局部混合/.test(name))info='高度聚合后，用三位置逐通道卷积补充相邻特征，再进入原字符分类器。序列长度不变。';
    if(n.id==='slots'&&/时间槽中点/.test(name))info='在每对相邻向量间插入算术均值，共 2T−1 个位置，复用原分类器。';
    root.querySelector('.am-info span').textContent=/汇总|固定Last对比/.test(name)?'这是多组实验的汇总，图中显示公共骨架。选择单个实验可查看具体改动。':info;
  }
  function startDrag(e,n){
    select(n);const pt=ev=>new DOMPoint(ev.clientX,ev.clientY).matrixTransform(svg.getScreenCTM().inverse());
    const s=pt(e),initial=[n.dx,n.dy];n.g.setPointerCapture(e.pointerId);
    n.g.onpointermove=ev=>{const at=pt(ev);n.dx=Math.max(-24,Math.min(24,initial[0]+at.x-s.x));n.dy=Math.max(-28,Math.min(28,initial[1]+at.y-s.y));position()};
    n.g.onpointerup=n.g.onpointercancel=()=>{n.g.onpointermove=null;layout()[n.id]={...layout()[n.id],dx:n.dx,dy:n.dy};persist()};
  }
  root.querySelector('[data-layout-reset]').onclick=()=>{delete layouts[name];persist();draw()};
  root.querySelector('[data-rename]').onclick=()=>{const n=selected,v=prompt('部件显示名称',n.title.textContent);if(!v?.trim())return;layout()[n.id]={...layout()[n.id],label:v.trim().slice(0,30)};persist();draw();select(nodes.find(x=>x.id===n.id))};
  const displayNames = {
    '替换线·Stage2 渐进 DyT':'Stage 2 · 归一化换 DyT',
    '替换线·RCTC 宽度条带卷积':'RCTC · 宽度注意力换卷积',
    '替换线·渐进换门控FFN':'首块 FFN · 渐进换 ConvGLU',
    '替换线·渐进换方向卷积':'首块卷积 · 渐进换 InceptionNeXt',
    '主线·双路门控识别头':'识别头 · 双路门控增强',
    '替换线·首块归一化渐进替换':'首块归一化 · 渐进换 DyT',
    '替换线·双路识别头局部混合':'识别头 · 双路相邻位置混合',
    '主线·双路横向采样':'输入 · LR＋HR 横向采样',
    '替换线·双路字符计数':'识别头 · LR＋HR 字符计数',
    '替换线·双LR字符计数':'识别头 · 双 LR 字符计数',
    '替换线·识别头按列自适应聚合':'识别头 · 按列内容选择高度',
    '替换线·识别头位置对照':'识别头 · 只用列位置（对照）',
    '主线·可学习时间槽':'识别头 · 学习插入字符位置',
    '主线·时间槽中点':'识别头 · 固定插入中点（对照）',
    '主线·字符分隔辅助':'训练期 · 教模型分隔字符',
    '主线·同数据无分隔对照':'训练期 · 同数据对照',
    'SAFM＋LSK空间选择＋Reverse':'多尺度增强＋空间选择＋反向课程',
    '官方单LR基线':'原 Tiny · 单路低清训练',
    'Order-Reverse':'原 Tiny · 反向质量课程',
    '替换线·方向卷积':'首个局部块 · 换成方向卷积',
    '替换线·局部卷积重置':'首个局部块 · 重置原卷积（对照）',
    '替换线·首层DyT':'首个局部块 · 归一化换成 DyT',
    '替换线·首层仿射':'首个局部块 · 仅保留仿射（对照）',
    'Aligned-E1':'对齐协议 · 单路低清训练',
    'Aligned-E3B':'对齐协议 · Tiny 置信度蒸馏',
    'Aligned-E3B-BaseT':'对齐协议 · Base 置信度蒸馏',
    'Aligned-Cap':'对齐协议 · Tiny 渐进蒸馏与限幅',
    'Aligned-Cap-BaseT':'对齐协议 · Base 渐进蒸馏与限幅',
    'Aligned-Full':'对齐协议 · 完整渐进蒸馏',
    'Domain-L':'双路低清监督','Domain-H':'高清辅助监督',
    'Domain-LK':'双路低清＋蒸馏','Domain-HK':'高清辅助＋蒸馏',
    'StageAux-S1':'正向质量课程','StageAux-S2':'正向质量课程＋蒸馏',
    'Order-Mixed':'随机混合质量','Order-MR':'固定中画质辅助',
  };
  const history = root.querySelector('[data-history]');
  const keyComparisons = ['官方单LR基线','SAFM＋LSK空间选择＋Reverse','Order-Reverse'];
  const recentGroups = [
    ['主线·双路门控识别头','主线·双路横向采样','主线·可学习时间槽','主线·时间槽中点','主线·字符分隔辅助','主线·同数据无分隔对照'],
    ['替换线·Stage2 渐进 DyT','替换线·RCTC 宽度条带卷积','替换线·渐进换门控FFN','替换线·渐进换方向卷积','替换线·首块归一化渐进替换','替换线·双路识别头局部混合','替换线·双LR字符计数','替换线·双路字符计数','替换线·识别头按列自适应聚合','替换线·识别头位置对照','替换线·方向卷积','替换线·局部卷积重置','替换线·首层DyT','替换线·首层仿射'],
  ];
  function choose(initial) {
    const groups = new Map();
    for (const run of runs) {
      const group = groupName(run.name);
      const latest = groups.get(group);
      if (!latest || run.create_time > latest.create_time) groups.set(group,run);
    }
    const recent = recentGroups[lane].filter(n => groups.has(n) || presets.includes(n));
    recent.sort((a,b) => (groups.get(b)?.create_time || '').localeCompare(groups.get(a)?.create_time || ''));
    const comparisons = keyComparisons.filter(n => (lane===0 || n===keyComparisons[0]) && (groups.has(n) || presets.includes(n)));
    const used = new Set([...recent,...comparisons]);
    const archived = history.checked ? [...groups.keys()].filter(n => !used.has(n) && isReplace(n)===Boolean(lane))
      .sort((a,b) => (groups.get(b).create_time || '').localeCompare(groups.get(a).create_time || '')) : [];
    const options = [['近期实验',recent],['关键对照',comparisons],['旧实验 · 从新到旧',archived]]
      .filter(([,items]) => items.length).map(([label,items]) => {
        const group = document.createElement('optgroup');
        group.label = label;
        for (const item of items) group.append(new Option(displayNames[item] || item,item));
        return group;
      });
    sel.replaceChildren(...options);
    name = [...used,...archived].includes(initial) ? initial : recent[0];
    sel.value = name;
    for(const b of root.querySelectorAll('[data-route]')) b.setAttribute('aria-pressed',String(Number(b.dataset.route)===lane));
    draw();results();drawMilestone();
  }
  history.onchange = () => choose(name);
  async function api(path){const r=await fetch('/api/v1/'+path+'?project=svtr',{cache:'no-store'});if(!r.ok)throw Error(r.status);return (await r.json()).data}
  const completedMetrics = new Map();
  async function results(){
    const seq=++timer, host=root.querySelector('.am-result');
    root.querySelector('.am-verdict').textContent=lane===0?'主线保留 SAFM＋LSK＋Reverse。Dev837 三种子均值为词准 68.897%、CER 18.553%。新增字符位置实验已完成，学习版优于固定中点，但未超过同种子原链路。':'替换线保留原 Tiny。seed42 的 DyT 与仿射对照词准均为 67.622%，CER 分别为 19.637% 和 19.475%。方向卷积已完成。当前在 LR＋HR 双路中验证训练期字符计数监督。';const matching=runs.filter(r=>groupName(r.name)===name);
    if(!matching.length){host.textContent=/方向卷积|局部卷积重置/.test(name)?'已排队 · 等待前序模型释放 GPU 并登记原生曲线。':'等待 SwanLab 实验索引。';return}
    if (!host.textContent) host.textContent='读取原生记录…';
    try{
      const data=await Promise.all(matching.map(async r=>{
        if (completedMetrics.has(r.id)) return completedMetrics.get(r.id);
        const tags = ['开发/词准确率_percent','开发/CER_percent'];
        if (r.status === 0) tags.push('训练/lr');
        const [w,c,lr]=await Promise.all(tags.map(async tag=>(await api('experiment/'+r.id+'/tag/'+encodeURIComponent(tag)).catch(()=>null))?.list?.at(-1)));
        const seed=r.name.match(/(?:·\s*)?s(\d+)/)?.[1]||'—';const step=Math.max(w?.index||0,lr?.index||0);
        const row = `s${seed}　${r.status===0?'训练中':r.status===1?'已结束':'已中断'} · ${step?step+' 步':'见历史记录'}　开发集词准 ${w?Number(w.data).toFixed(3)+'%':'—'}　CER ${c?Number(c.data).toFixed(3)+'%':'—'}`;
        if (r.status===1 && w && c) completedMetrics.set(r.id,row);
        return row;
      }));
      if(seq===timer)host.textContent=data.join('\n');
    }catch{if(seq===timer)host.textContent='该记录的指标请见原生训练曲线。'}
  }
  sel.onchange=()=>{name=sel.value;draw();results()};
  for(const b of root.querySelectorAll('[data-route]'))b.onclick=()=>{lane=Number(b.dataset.route);archive.open=false;choose()};
  async function refresh(){try{runs=(await api('project')).experiments;choose(name)}catch{root.querySelector('.am-result').textContent='SwanLab 索引暂不可用。'}}
  let milestone;
  const progress = root.querySelector('.am-progress');
  function drawMilestone() {
    const row = milestone?.routes?.[lane];
    const amount = progress.querySelector('strong');
    const clock = progress.querySelector('.am-eta');
    const label = progress.querySelector('.am-progress-summary span');
    const bar = progress.querySelector('progress');
    const research = milestone?.research;
    if (research) {
      const overall = root.querySelector('.am-overall');
      const remaining = research.evidence.filter(item=>!item.met).length;
      const best = research.best?.accuracy;
      const gap = best == null ? null : Math.max(0,research.target-best);
      overall.querySelector('strong').textContent = gap == null ? '—' : gap.toFixed(2)+' pp';
      overall.querySelector('.am-research-score').textContent = best == null ? '等待三种子结果' :
        '候选 '+best.toFixed(2)+'% · 双路原头 '+research.baseline.accuracy.toFixed(2)+'% · 目标 '+research.target.toFixed(0)+'%';
      root.querySelector('.am-evidence-title').textContent = (research.evidence.length-remaining)+' / '+research.evidence.length;
      root.querySelector('.am-estimate').textContent = '待补 '+remaining+' 项 · 达标且数据到位后 '+research.paper_days;
      root.querySelector('.am-proof').title = research.evidence.map(item=>(item.met?'已具备 ':'待补 ')+item.label).join('；');
    }
    if (milestone?.parts) {
      const parts=milestone.parts;
      root.querySelector('.am-parts-total').textContent=parts.explored+' / '+parts.total;
      root.querySelector('.am-parts-note').textContent='已替换功能族 · 拆解 59 项已归档';
    }
    if (!row) return;
    const remaining = row.remaining>0 ? Math.max(1,Math.round(row.remaining)) : 0;
    amount.textContent = remaining + '%';
    bar.value = 100-row.remaining;
    const stale = row.phase==='running' && Date.now()/1000-milestone.updated_at > 90;
    if (row.phase==='complete') {
      label.textContent = '已收尾';
      clock.textContent = '训练、测试与汇总已完成';
    } else {
      label.textContent = '剩余工作量';
      if (row.phase==='blocked' || stale) {
        clock.textContent = '预计时间待更新';
      } else {
        const minutes = Math.max(1,Math.ceil(row.seconds/60));
        const end = new Date((milestone.updated_at+row.seconds)*1000).toLocaleTimeString('zh-CN',{
          timeZone:'Asia/Shanghai',hour:'2-digit',minute:'2-digit',hour12:false
        });
        clock.textContent = '约 '+minutes+' 分钟 · '+end+' 北京时间';
      }
    }
  }
  async function updateMilestone() {
    try {
      const response = await fetch('/research/static/assembly-progress.json',{cache:'no-store'});
      if (!response.ok) return;
      milestone = await response.json();
      drawMilestone();
    } catch {}
  }
  updateMilestone();
  setInterval(() => {if (!document.hidden) updateMilestone()},20000);
  choose();refresh();
  setInterval(async () => {
    if (document.hidden) return;
    try {
      const next=(await api('project')).experiments;
      const added=next.length!==runs.length;
      const selectedRuns=next.filter(run=>groupName(run.name)===name);
      runs=next;
      if (added) choose(name);
      else if (selectedRuns.some(r=>r.status===0 || !completedMetrics.has(r.id))) results();
    } catch {}
  },60000);
})();
