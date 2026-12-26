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
  main.append(root, oof, archive);
  root.innerHTML = `<header><div class="am-heading"><small>SVTRv2 TINY　/　模型装配图</small><h1>从文字图像到识别结果</h1>
  <nav><button data-route="0">① TextZoom · 课程与加装</button><button data-route="1">② 原模型 · 部件替换</button></nav></div>
  <details class="am-tracker-wrap"><summary>研究与队列进度</summary><div class="am-tracker">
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
  </aside></div></details></header>
  <div class="am-tools"><label>实验 <select aria-label="选择实验"></select></label><label><input type="checkbox" data-history> 显示旧实验</label><div class="am-actions"><button data-training aria-pressed="false">训练数据流</button><button data-explode aria-pressed="false" aria-expanded="false" aria-controls="svtr-parts-deck">拆开部件</button><button data-play aria-pressed="true">暂停动画</button></div></div>
  <div class="am-scene">
    <div class="am-samples" aria-label="选择图像"><button data-sample="short">短词</button><button data-sample="blur">低清错例</button><button data-sample="long">长文本</button><button data-sample="repeat">重复字符</button></div>
    <button data-view aria-pressed="false">查看配对 HR</button>
    <span class="am-legend"><i></i> 原版 <i></i> 修改 <i></i> 训练 <span class="am-training-key" hidden>蓝色标注 · 紫色梯度</span></span>
  </div>
  <div class="am-scroll"><div class="am-diagram-plane">
    <svg class="am-rail" viewBox="0 0 1180 355" aria-label="从左向右的识别链路。点按部件查看计算过程"></svg>
    <svg class="am-part-wires" aria-hidden="true"></svg>
    <div class="am-deck" id="svtr-parts-deck" hidden aria-label="内部部件"></div>
  </div></div>
  <div class="am-inspect">
    <div class="am-info" aria-live="polite"><b></b><span></span><div class="am-operator-detail" hidden><small>算子示意</small></div><div class="am-feature" hidden><canvas width="400" height="104" role="img" aria-label="真实特征响应"></canvas><small></small></div></div>
    <div class="am-demo"><div class="am-demo-header"><strong>运行示例</strong><small>原版 Tiny · seed42 Last</small></div>
    <div class="am-demo-body"><img alt="TextZoom 样本"><div><small>标注</small><b data-target>—</b></div><div><small>CTC 输出</small><b data-output>—</b></div></div>
    <div class="am-ctc" aria-label="CTC 帧与置信度"></div>
    <div class="am-demo-note">每格是模型在该时间步的最高概率类别。</div></div>
  </div>
  <div class="am-result" aria-live="polite"></div><p class="am-verdict"></p>`;
  const sel=root.querySelector('select'), svg=root.querySelector('.am-rail');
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
    stage2:['Stage 2','三层全局注意力块，继续混合序列特征。','stack'],
    grid:['恢复二维网格','Feat2D 按编码时保存的高度和宽度还原空间布局。','stack'],
    width:['RCTC 宽度交互','各行独立沿文字宽度交互，再做高度聚合。','roller'],
    neck:['末端 SAFM','按通道分尺度池化、过滤并调制编码器特征。','fan'],
    lsk:['LSK 空间选择','在不同感受野间进行空间选择，输出仍是二维特征。','gear'],
    fusion:['跨尺度融合','从 Stage 0 引入浅层特征，与末端深层特征融合。','roller'],
    head:['RCTC 高度聚合','沿高度加权汇聚，得到每个时间步的向量。','funnel'],
    slots:['字符时间槽','相邻向量间插入中点，T 个位置变为 2T−1 个。学习版另用特征差预测中点残差。','roller'],
    fc:['CTC 分类','把每个列向量映射成字符与 blank 的分数。','screen'],
    output:['贪心解码','逐帧取最大类别，先合并连续重复，再删除 blank。','screen'],
    target:['人工标注','同一份转写分别编码为 CTC 标签和 SGM 子串监督。','screen'],
    update:['AdamW','联合损失的梯度回到参与训练的学生网络。','gear'],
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
  let lane=new URLSearchParams(location.search).get('direction')==='replacement'?1:0, name, selected, runs=[], nodes=[], edges=[], timer=0;
  let training=false, exploded=false, playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;
  let examples, view='lr', example='short', start=performance.now(), clockStopped=start;
  const trainingParts=new Set(['course','sgm','loss','teacher','aux','augment','stochastic','target','update']);
  function groupName(s){return s.split('|')[0].replace(/\s*(?:·\s*)?s\d+(?:-\d+)?\s*$/,'').trim()}
  function isReplace(s){return /替换|功能拆解/.test(s)}
  function describe(n) {
    const re=p=>p.test(n), control=re(/对照|固定|仿射/);
    const slot=re(/时间槽/),boundary=re(/字符分隔|无分隔/), retained=slot||boundary||re(/SAFM[＋+]LSK|末端SAFM|早层SAFM[＋+]/);
    const norm=re(/首层|首块归一化/), replace=isReplace(n);
    const items=['input','stem','stage0'];
    if(re(/早层/))items.push('early');
    items.push('stage1','stage2','grid');
    if(retained||re(/SAFM|等参数局部卷积|128通道等参数/))items.push('neck');
    if(retained||re(/LSK/))items.push('lsk');
    if(re(/跨尺度|频率|简单跨尺度/))items.push('fusion');
    if(re(/规范字形/)&&!re(/仅规范字形/))items.push('glyph');
    items.push('width','head');if(slot||re(/双路识别头局部混合|双路门控识别头/))items.push('slots');items.push('fc','output');
    const side=['sgm','loss','target','update'];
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
    if(/汇总|固定Last对比/.test(n))return {items:['input','stem','stage0','stage1','stage2','grid','width','head','fc','output'],side:['sgm','loss','target','update'],labels:{},norm:false};
    if(localHead)labels.course='配对 HR 辅路';
    if(wide)labels.course='配对 HR 辅路';
    if(countHead)labels.course=re(/双LR/)?'同图第二次前向':'配对 HR 辅路';
    return {items,side,labels,norm,heightQuery,countHead,wide,lateNorm,strip};
  }
  const operators={
    stem:'conv',stage0:'local',stage1:'hybrid',stage2:'attention',grid:'reshape',
    width:'rowAttention',neck:'scales',lsk:'receptive',head:'meanHeight',fc:'logits',
    output:'collapse',target:'target',sgm:'substring',loss:'loss',update:'gradient',
    early:'modulation',fusion:'fuse',glyph:'local',slots:'splice',teacher:'target',
    aux:'loss',stochastic:'dropout',augment:'resize',replace:'norm'
  };
  function operatorFor(id,plan){
    if(id==='width'&&plan.strip)return 'strip';
    if(id==='head'&&plan.heightQuery)return 'query';
    if(id==='slots'&&/门控/.test(name))return 'gatedResidual';
    if(id==='slots'&&/局部混合/.test(name))return 'sequenceConv';
    if((id==='neck'||id==='early')&&/普通|局部卷积|早层卷积|等参数/.test(plan.labels[id]||''))return 'conv';
    if(id==='replace'){
      if(/DyT|归一化/.test(name))return 'dyt';
      if(/卷积/.test(name))return 'strip';
      if(/FFN|ConvGLU/.test(name))return 'ffn';
    }
    return operators[id];
  }

  function draw(){
    const p=describe(name);
    const prior=selected?.id;
    root.querySelector('.am-training-key').hidden=!training;
    svg.replaceChildren();nodes=[];edges=[];
    plane.style.setProperty('--chain-min-width', Math.max(980,p.items.length*105)+'px');
    svg.setAttribute('viewBox', training?'0 0 1180 322':'0 72 1180 163');
    const defs=shape(svg,'defs',{});
    const pat=shape(defs,'pattern',{id:'dots',width:18,height:18,patternUnits:'userSpaceOnUse'});
    shape(pat,'circle',{cx:2,cy:2,r:1,fill:'#dce8e9'});
    shape(svg,'rect',{width:1180,height:322,fill:'url(#dots)'});
    const layer=shape(svg,'g',{}), parts=shape(svg,'g',{});
    const side=p.side.filter(id=>!trainingParts.has(id)||training);
    function add(id,x,y) {
      const [label,info]=catalog[id];
      const changed=['early','neck','lsk','fusion','glyph','slots','replace'].includes(id)||
        id==='head'&&p.heightQuery||id==='input'&&p.wide||id==='width'&&p.strip;
      const tone=trainingParts.has(id)?'train':changed?'mod':'base';
      const title=p.labels[id]||label;
      const g=shape(parts,'g',{tabindex:0,role:'button','aria-label':title,'data-part':id,transform:`translate(${x} ${y})`});
      shape(g,'rect',{x:-47,y:-38,width:94,height:100,rx:10,fill:'transparent',class:'am-hit'});
      const glyph=shape(g,'g',{class:'am-symbol'});
      if(id==='input'||id==='course'){
        shape(glyph,'rect',{x:-43,y:-23,width:86,height:46,rx:6,fill:'#e3eeed',stroke:'#96b9bd'});
        shape(glyph,'image',{x:-40,y:-20,width:80,height:40,'data-photo':id,preserveAspectRatio:'xMidYMid meet'});
      }else if(id==='output'||id==='target'){
        shape(glyph,'rect',{x:-41,y:-20,width:82,height:40,rx:7,fill:tone==='train'?'#fff2da':'#e1f4ef',stroke:tone==='train'?'#c8a166':'#6aa592'});
        shape(glyph,'text',{x:0,y:5,'text-anchor':'middle',fill:'#214a48','font-size':14,'font-weight':750,'data-svg-text':id},'—');
      }else{
        const figure=svtrFigure(operatorFor(id,p),{tone});
        for(const [key,value] of Object.entries({x:-49,y:-24,width:98,height:48}))figure.setAttribute(key,value);
        glyph.append(figure);
      }
      shape(g,'circle',{cx:0,cy:57,r:2.6,class:'am-socket'});
      shape(g,'text',{x:0,y:40,'text-anchor':'middle',fill:'#253f4a','font-size':12,'font-weight':660},title);
      const node={id,g,glyph,x,y,info,label:title,tone};nodes.push(node);
      g.onclick=()=>select(node);
      g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(node)}};
      return node;
    }
    p.items.forEach((id,i)=>add(id,58+i*1064/(p.items.length-1),151));
    const upper={course:65,augment:215,stochastic:415,teacher:921};
    const lower={target:320,sgm:610,aux:770,loss:925,update:1100};
    for(const id of side){
      if(id==='replace'){
        const anchor=nodes.find(n=>n.id===(p.lateNorm?'stage2':'stage0'));
        add(id,anchor.x,training?53:144);
        if(!training){
          // Keep replacement visible above its target without moving the main rail.
          const replacement=nodes.at(-1);
          replacement.y=51;
          replacement.g.setAttribute('transform',`translate(${replacement.x} 51)`);
          svg.setAttribute('viewBox','0 0 1180 235');
        }
      }else add(id,upper[id]??lower[id],id in upper?45:263);
    }
    function connect(from,to,kind='main',custom){
      const a=nodes.find(n=>n.id===from),b=nodes.find(n=>n.id===to);
      if(!a||!b)return;
      const d=custom?custom(a,b):`M${a.x} ${a.y} L${b.x} ${b.y}`;
      shape(layer,'path',{d,class:`am-wire ${kind}`});
      if(kind==='replace')return;
      shape(layer,'path',{d,class:`am-wire-active ${kind}`,
        style:`--delay:${edges.length*.13}s`});
      edges.push({from,to});
    }
    p.items.slice(1).forEach((id,i)=>connect(p.items[i],id));
    if(side.includes('replace'))connect('replace',p.lateNorm?'stage2':'stage0','replace');
    if(p.items.includes('fusion')){
      connect(p.items.includes('early')?'early':'stage0','fusion','main',(a,b)=>`M${a.x} ${a.y} Q${(a.x+b.x)/2} ${a.y-85} ${b.x} ${b.y}`);
    }
    if(training){
      const decoderInput=p.items[p.items.indexOf('width')-1];
      for(const id of ['course','augment']) connect(id,'input','train');
      connect('target','sgm','label');connect('target','loss','label',(a,b)=>`M${a.x} ${a.y} L${a.x} 216 H${b.x} V${b.y}`);
      connect(decoderInput,'sgm','train');
      connect('fc','loss','train');connect('sgm','loss','train');
      connect('teacher','loss','train');
      connect(p.countHead?'head':'fc','aux','train');connect('aux','loss','train');
      connect('loss','update','train');
      connect('update','stage2','gradient',(a,b)=>`M${a.x} ${a.y} C${a.x} 220 ${b.x} 212 ${b.x} ${b.y}`);
      connect('stage2','stem','gradient',(a,b)=>`M${a.x} ${a.y} Q${(a.x+b.x)/2} 212 ${b.x} ${b.y}`);
      connect('update','fc','gradient',(a,b)=>`M${a.x} ${a.y} Q${a.x+20} 200 ${b.x} ${b.y}`);
      connect('stochastic','stage0','train');
    }
    renderDeck();
    select(nodes.find(n=>n.id===prior)||nodes.find(n=>n.id===(p.strip?'width':side.includes('replace')?'replace':'input')));
    renderExample();
    svg.classList.toggle('is-paused',!playing);
  }
  function select(n){
    selected=n;
    root.querySelector('.am-operator-detail').hidden=true;
    for(const button of deck.querySelectorAll('[data-operator-name][aria-pressed=true]'))button.setAttribute('aria-pressed','false');
    for(const o of nodes)o.g.setAttribute('aria-pressed',String(o===n));
    root.querySelector('.am-info b').textContent=n.label;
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
    renderFeature();
    drawPartWires();
    root.querySelector('.am-info span').textContent=/汇总|固定Last对比/.test(name)?'这是多组实验的汇总，图中显示公共骨架。选择单个实验可查看具体改动。':info;
  }
  const pieces={
    input:[['photo','图像成对','TextZoom 的 LR 与 HR 对应同一段文字。'],['resize','比例分桶','MSR 按实际宽高比分桶后缩放。']],
    stem:[['conv','卷积采样','卷积窗口滑过像素，生成二维特征网格。'],['norm','BatchNorm','Stem 在卷积后做通道归一化。']],
    stage0:[['local','局部分组卷积','同组通道在邻域内混合笔画。'],['ffn','通道 FFN','在每个位置单独更新通道。'],['norm','归一化','控制残差分支汇合后的幅度。']],
    stage1:[['local','局部混合','先在局部网格提取笔画。'],['attention','全局混合','展平网格后跨位置交互。']],
    stage2:[['attention','全局注意力','查询与所有位置的键计算关联。'],['residual','残差更新','将本层变换与输入相加。']],
    grid:[['reshape','序列到网格','按缓存的 H、W 还原二维位置。']],
    early:[['scales','早层多尺度','用浅层特征提取多尺度结构。'],['modulation','残差调制','把额外视觉响应加回主路。']],
    neck:[['scales','多尺度分支','不同池化尺度各自提取结构。'],['modulation','空间调制','合并尺度后逐位置调制输入。']],
    lsk:[['receptive','大感受野','生成不同感受野的空间响应。'],['gate','空间门控','每个位置分别分配分支权重。']],
    fusion:[['fuse','浅层与深层融合','对齐空间大小，再融合两级特征。']],
    glyph:[['local','字形特征','把局部字形线索送进识别头。']],
    width:[['reshape','按行展开','每个高度行独立沿宽度交互。'],['rowAttention','宽度注意力','融合行内文字上下文。']],
    head:[['query','字符查询','对同一列不同高度的特征打分。'],['meanHeight','加权求和','沿高度汇聚，形成宽度序列。']],
    slots:[['splice','插入时间槽','在相邻列向量之间添加中点。']],
    fc:[['logits','线性分类','每个位置生成字符和 blank 的分数。']],
    output:[['argmax','取最大类别','挑选每帧得分最高的类别。'],['collapse','合并与删除','先合并相邻重复，再删 blank。L L ∅ L 最终输出 LL。']],
    course:[['course','辅助视图','辅助路与主路共享学生权重。']],
    augment:[['resize','输入增强','改变训练图像的像素或形状。']],
    stochastic:[['dropout','残差分支','训练时随机跳过残差变换。']],
    target:[['target','转写标签','同一份文字分别用于 CTC 转写和子串监督。']],
    sgm:[['substring','子串与邻字','训练期从转写构造子串及邻字目标。']],
    teacher:[['target','冻结教师','教师输出为学生训练提供额外目标。']],
    aux:[['loss','辅助损失','辅助目标在训练时计入总损失。']],
    loss:[['loss','CTC 与 SGM','两项损失回传到共享的学生特征。']],
    update:[['gradient','梯度更新','用联合损失更新学生参数。']],
  };
  const plane=root.querySelector('.am-diagram-plane');
  const deck=root.querySelector('.am-deck');
  const partWires=root.querySelector('.am-part-wires');
  const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)');
  let deckGeneration=0;

  function partsFor(node,plan){
    if(node.id==='width'&&plan.strip)return [pieces.width[0],['strip','多尺度条带卷积','沿宽度使用 3、7、11 三种卷积核。']];
    if(node.id==='head'&&plan.heightQuery)return [['query','按列构造查询','先根据当前列生成查询，再对高度打分。'],pieces.head[1]];
    if(node.id==='slots'&&/门控/.test(name))return [['sequenceConv','五位置卷积','逐通道卷积取相邻位置的响应。'],['gatedResidual','门控残差','对卷积响应逐通道门控后加回原序列。']];
    if(node.id==='slots'&&/局部混合/.test(name))return [['sequenceConv','三位置卷积','逐通道混合前、中、后三个位置，序列长度保持不变。']];
    if(node.id==='replace')return [[operatorFor('replace',plan),node.label,node.info]];
    if(node.id==='course'&&!/Reverse/.test(node.label))return [['photo',node.label,'第二路使用当前实验指定的辅助视图。']];
    if((node.id==='neck'||node.id==='early')&&/普通|局部卷积|早层卷积/.test(node.label))return [['conv','局部卷积','该对照在这个位置使用普通卷积。']];
    return pieces[node.id]||[];
  }

  function drawPartWires(){
    partWires.replaceChildren();
    if(deck.hidden)return;
    const origin=plane.getBoundingClientRect();
    for(const section of deck.querySelectorAll('[data-owner]')){
      const owner=nodes.find(n=>n.id===section.dataset.owner);
      if(!owner)continue;
      const a=owner.glyph.getBoundingClientRect(),b=section.getBoundingClientRect();
      const x1=a.left+a.width/2-origin.left,y1=a.bottom-origin.top+35;
      const x2=b.left+b.width/2-origin.left,y2=b.top-origin.top+3;
      const bend=(y1+y2)/2;
      shape(partWires,'path',{d:`M${x1} ${y1} C${x1} ${bend} ${x2} ${bend} ${x2} ${y2}`,class:owner===selected?'selected':''});
    }
  }
  new ResizeObserver(drawPartWires).observe(plane);

  function movePieces(open){
    if(reduceMotion.matches||!playing)return [];
    return Array.from(deck.querySelectorAll('[data-operator-name]')).map((button,i)=>{
      const owner=nodes.find(n=>n.id===button.closest('[data-owner]').dataset.owner);
      const origin=owner.glyph.getBoundingClientRect(),target=button.getBoundingClientRect();
      const dx=origin.left+origin.width/2-target.left-target.width/2;
      const dy=origin.top+origin.height/2-target.top-target.height/2;
      const folded={transform:`translate(${dx}px,${dy}px) scale(.24)`,opacity:0};
      const spread={transform:'translate(0,0) scale(1)',opacity:1};
      return button.animate(open?[folded,spread]:[spread,folded],{
        duration:open?440:260,delay:open?(i%5)*30:0,fill:open?'backwards':'forwards',easing:'cubic-bezier(.2,.74,.27,1)'
      }).finished.catch(()=>{});
    });
  }
  function renderDeck(animate=false){
    deckGeneration+=1;
    deck.hidden=!exploded;
    deck.replaceChildren();
    root.classList.toggle('am-exploded',exploded);
    if(!exploded){drawPartWires();return}
    const plan=describe(name);
    const primary=document.createElement('div'),side=document.createElement('div');
    primary.className='am-breakdown-row';
    side.className='am-breakdown-side';
    const count=plan.items.length;
    primary.style.gridTemplateColumns=`repeat(${count},minmax(0,1fr))`;
    for(const node of nodes){
      const list=partsFor(node,plan);
      if(!list.length)continue;
      const group=document.createElement('section');
      group.dataset.owner=node.id;
      const heading=document.createElement('h3');
      heading.textContent=node.label;
      group.append(heading);
      for(const [kind,part,detail] of list){
        const button=document.createElement('button');
        button.type='button';
        button.dataset.operatorName=kind;
        button.setAttribute('aria-pressed','false');
        const title=document.createElement('b');
        title.textContent=part;
        button.append(svtrFigure(kind,{animate:true,tone:node.tone}),title);
        button.onclick=()=>{
          select(node);
          button.setAttribute('aria-pressed','true');
          root.querySelector('.am-info span').textContent=detail;
          const detailPanel=root.querySelector('.am-operator-detail');
          detailPanel.querySelector('svg')?.remove();
          detailPanel.prepend(svtrFigure(kind,{animate:true,tone:node.tone,label:part}));
          detailPanel.hidden=false;
        };
        group.append(button);
      }
      (plan.items.includes(node.id)?primary:side).append(group);
    }
    deck.append(primary);
    if(side.children.length)deck.append(side);
    drawPartWires();
    if(animate)movePieces(true);
  }

  const sampleData=()=>examples?.[example]?.views[view];
  function renderFeature(){
    const host=root.querySelector('.am-feature');
    const source=selected?.id;
    const grid=sampleData()?.maps[source];
    host.hidden=!grid;
    if(!grid)return;
    const canvas=host.querySelector('canvas'),ctx=canvas.getContext('2d');
    const w=canvas.width/grid[0].length,h=canvas.height/grid.length;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    grid.forEach((row,i)=>row.forEach((v,j)=>{
      ctx.fillStyle=`hsl(${180+v/14} 48% ${91-v*.23}%)`;
      ctx.fillRect(j*w,i*h,Math.ceil(w),Math.ceil(h));
    }));
    host.querySelector('small').textContent='原版示例 · 通道 RMS 特征响应（归一化）';
  }
  let frameNodes=[], shown=-1;
  function renderExample(){
    const data=sampleData();
    root.querySelectorAll('[data-sample]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.sample===example)));
    root.querySelector('[data-play]').textContent=playing?'暂停动画':'继续动画';
    if(!data)return;
    const record=examples[example];
    const preview=root.querySelector('.am-demo-body img');
    preview.src=data.image;
    const viewButton=root.querySelector('[data-view]');
    viewButton.textContent=view==='lr'?'查看配对 HR':'回到低清 LR';
    viewButton.setAttribute('aria-pressed',String(view==='hr'));
    root.querySelector('[data-target]').textContent=record.target;
    root.querySelector('.am-demo-note').textContent=`${view.toUpperCase()} · 原图 ${data.native.join('×')} → MSR ${data.resize.join('×')} · argmax：${data.frames.length} 帧 · ∅ 为空白`;
    const inline=svg.querySelector('[data-photo=input]');
    inline?.setAttribute('href',training?record.views.lr.image:data.image);
    const course=svg.querySelector('[data-photo=course]');
    if(course){
      const label=nodes.find(n=>n.id==='course')?.label || '';
      course.setAttribute('href',/配对 HR/.test(label)?record.views.hr.image:record.views.lr.image);
    }
    const target=svg.querySelector('[data-svg-text=target]');
    if(target)target.textContent=record.target.slice(0,8);
    const trace=root.querySelector('.am-ctc');
    frameNodes=data.frames.map((char,i)=>{
      const token=document.createElement('span');
      token.textContent=char||'∅';
      token.title=`帧 ${i+1} · ${Math.round(data.probability[i]*100)}%`;
      token.style.setProperty('--prob',data.probability[i]);
      if(!char)token.className='blank';
      return token;
    });
    trace.replaceChildren(...frameNodes);
    shown=-1;
    renderFeature();
  }
  function renderTrace(now){
    const data=sampleData();
    if(data&&frameNodes.length){
      const time=(playing?now:clockStopped)-start;
      const sweep=data.frames.length*105;
      const phase=((time%(sweep+2100))+(sweep+2100))%(sweep+2100);
      const index=Math.min(data.frames.length,Math.max(0,Math.floor((phase-420)/105)+1));
      if(index!==shown){
        let output='';
        for(let i=0;i<index;i++)if(data.frames[i]&&data.frames[i]!==data.frames[i-1])output+=data.frames[i];
        if(index===data.frames.length)output=data.prediction;
        root.querySelector('[data-output]').textContent=output||'—';
        const screen=svg.querySelector('[data-svg-text=output]');
        if(screen)screen.textContent=output.length>8?'…'+output.slice(-7):output||'—';
        frameNodes.forEach((node,i)=>node.classList.toggle('read',i<index));
        if(index>0){
          const latest=frameNodes[index-1],trace=latest.parentElement;
          if(latest.offsetLeft+latest.offsetWidth>trace.scrollLeft+trace.clientWidth)trace.scrollLeft=latest.offsetLeft-trace.clientWidth+latest.offsetWidth+12;
        }else frameNodes[0].parentElement.scrollLeft=0;
        shown=index;
      }
    }
    requestAnimationFrame(renderTrace);
  }
  root.querySelector('[data-training]').onclick=e=>{training=!training;e.currentTarget.setAttribute('aria-pressed',String(training));draw()};
  root.querySelector('[data-explode]').onclick=async e=>{
    const button=e.currentTarget;
    exploded=!exploded;
    button.setAttribute('aria-pressed',String(exploded));
    button.setAttribute('aria-expanded',String(exploded));
    button.textContent=exploded?'合上部件':'拆开部件';
    if(exploded){renderDeck(true);return}
    const generation=++deckGeneration;
    root.classList.remove('am-exploded');
    await Promise.all(movePieces(false));
    if(generation===deckGeneration&&!exploded)renderDeck();
  };
  root.querySelector('[data-play]').onclick=()=>{
    const now=performance.now();
    if(playing)clockStopped=now;else start+=now-clockStopped;
    playing=!playing;
    svg.classList.toggle('is-paused',!playing);
    root.classList.toggle('am-paused',!playing);
    root.querySelector('[data-play]').setAttribute('aria-pressed',String(playing));
    root.querySelector('[data-play]').textContent=playing?'暂停动画':'继续动画';
  };
  function restartExample(){
    start=clockStopped=performance.now();
    renderExample();
  }
  root.querySelector('[data-view]').onclick=()=>{view=view==='lr'?'hr':'lr';restartExample()};
  for(const button of root.querySelectorAll('[data-sample]'))button.onclick=()=>{example=button.dataset.sample;restartExample()};
  fetch('/research/static/svtr-examples.json').then(r=>{if(!r.ok)throw Error(r.status);return r.json()})
    .then(data=>{examples=data;restartExample()})
    .catch(()=>{root.querySelector('.am-demo-note').textContent='运行样本暂不可用。'});
  requestAnimationFrame(renderTrace);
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
    name = [...used,...archived].includes(initial) ? initial : lane===0?'官方单LR基线':recent[0];
    sel.value = name;
    for(const b of root.querySelectorAll('[data-route]')) b.setAttribute('aria-pressed',String(Number(b.dataset.route)===lane));
    draw();results();drawMilestone();
  }
  history.onchange = () => choose(name);
  async function api(path){const r=await fetch('/api/v1/'+path+'?project=svtr',{cache:'no-store'});if(!r.ok)throw Error(r.status);return (await r.json()).data}
  const completedMetrics = new Map();
  async function results(){
    const seq=++timer, host=root.querySelector('.am-result');
    root.querySelector('.am-verdict').textContent='历史实验采用开发集记录。五折结论可从下方结果页查看。';
    const matching=runs.filter(r=>groupName(r.name)===name);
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
  root.classList.toggle('am-paused',!playing);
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
