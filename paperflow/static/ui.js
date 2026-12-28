const drawings = {
  plus:'M12 5v14M5 12h14',close:'m6 6 12 12M6 18 18 6',back:'M19 12H5m6-6-6 6 6 6',
  check:'m5 12 4.5 4.5L19 7',arrow:'M4 12h15m-6-6 6 6-6 6',external:'M14 4h6v6M20 4l-9 9M11 5H5a1 1 0 0 0-1 1v13a1 1 0 0 0 1 1h13a1 1 0 0 0 1-1v-6',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3',
  upload:'M12 15V3M7 8l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3',
  source:'M8 6 2 12l6 6m8-12 6 6-6 6M14 4l-4 16',menu:'M4 6h16M4 12h16M4 18h16',
  manual:'M12 5c-4-2-7-2-10-1v15c3-1 6-1 10 1 4-2 7-2 10-1V4c-3-1-6-1-10 1v15',
  file:'M5 3h9l5 5v13H5zM14 3v6h5M8 13h8M8 17h6',
  task:'M5 3h14v18H5zM9 7h6M9 11h6M9 15h4',
  clock:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 7v5l3.5 2.5',
  test:'M9 3h6M10 3v7L4 19q-1 2 1 2h14q2 0 1-2l-6-9V3M8 14h8',
  wrench:'M14 4a6 6 0 0 1 6-1l-4 4 1 3 3 1 2-3a6 6 0 0 1-8 6L6 22l-4-4 8-8a6 6 0 0 1 4-6',
  metric:'M4 3v17h17M8 16v-4m5 4V6m5 10V9',
  play:'M7 4v16l13-8z',fold:'m8 5 7 7-7 7',info:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 11v5m0-9v.1',
  tick:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0m-13 0 3 3 5-6',alert:'M12 3 2 21h20L12 3ZM12 9v5m0 3v.1',
  refresh:'M20 9a8 8 0 1 0-1 8M20 4v5h-5',branch:'M6 3v11m12-5a9 9 0 0 1-9 9m0 0a3 3 0 1 1-6 0 3 3 0 0 1 6 0M21 6a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
  sliders:'M4 7h7m4 0h5M4 17h3m4 0h9M11 4h4v6h-4zM7 14h4v6H7z'
}
export const icon=(name,size=16)=>`<svg aria-hidden="true" viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${drawings[name]}"/></svg>`
export const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
export const time=s=>new Date(s).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false})
export const num=(n,digits=0)=>n==null?'—':n.toLocaleString('zh-CN',{maximumFractionDigits:digits})
export const api=d=>'/api/tasks/'+encodeURIComponent(d.id)
export const asset=(d,name)=>api(d)+'/assets/'+encodeURIComponent(name)
export const status={created:'已创建',running:'进行中',queued:'排队中',ready:'已就绪',checked:'已检查',eligible:'可训练',interrupted:'已中断',needs_review:'待核对',repair_pending:'待修复',waiting_for_input:'待补充',completed:'复算通过',passed:'通过',failed:'失败',inconclusive:'待核对'}
export const tone=s=>['waiting_for_input','needs_review','interrupted','inconclusive','repair_pending'].includes(s)?'warning':s==='failed'?'fail':['running','queued'].includes(s)?'active':['created','ready','checked'].includes(s)?'neutral':''
export const tag=(s,title=status[s]||s)=>`<span class="tag ${tone(s)}">${icon(tone(s)==='active'?'clock':tone(s)==='warning'||tone(s)==='fail'?'alert':'tick',14)}${esc(title)}</span>`
export const btn=(act,label,ico='arrow',type='secondary',more='')=>`<button class="${type}" type="button" data-action="${act}" ${more}>${ico?icon(ico):''}${esc(label)}</button>`
export const link=(href,label,ico='download',style='secondary')=>`<a class="btn ${style}" href="${esc(href)}">${icon(ico)}${esc(label)}</a>`
export const code=(text,range,delta=false)=>text.split('\n').map((line,i)=>{
  const kind=delta?(line.startsWith('-')?'removed':line.startsWith('+')?'added':''):range&&i+1>=range.first&&i+1<=range.last?'highlight':line.trim().startsWith('#')?'comment':''
  return `<div class="${kind}"><b>${i+1}</b>${esc(line)}</div>`
}).join('')
export const note=(title,body,action='',warn=false)=>`<div class="notebook ${warn?'warn':''}"><div><h4 class="icon-label">${icon(warn?'alert':'info')}${esc(title)}</h4>${body?`<p>${esc(body)}</p>`:''}</div>${action}</div>`

export function form(profiles){
  return `<div class="form-page"><div class="eyebrow">Paper2Agent　 /　实验工作台</div><h1>新建复现任务</h1>
  <p class="muted" style="margin:10px 0 23px">选择论文和实验范围，先验证方法实现。训练将在你确认后启动。</p>
  <form id="new-form" class="panel">
    <div class="field"><h3>01　选择目标实验</h3>
      <div class="choice-pair">${profiles.map((p,i)=>`<label class="choice"><input type="radio" name="profile" value="${p.key}" ${i===0?'checked':''}><span><b>${esc(p.title)}</b><small>${esc(p.scope)}</small><small>${i===0?'过去 96 步预测未来 96 步 · 测试 MSE':'分类知识蒸馏 · 测试 Top-1'}</small></span></label>`).join('')}</div>
      <div id="expected-files"></div></div>
    <div class="field"><h3>02　论文与材料</h3>
      <label class="drop" id="drop"><span class="mini-icon">${icon('file',25)}</span>
        <span><b id="pdf-name">默认使用任务卡中的论文</b><small>可拖入或选择相同版本的 PDF，最大 32 MiB</small></span>
        <span class="btn secondary">选择 PDF</span>
        <input type="file" name="paper" accept="application/pdf,.pdf" aria-label="选择论文 PDF">
      </label>
      <div class="row"><small>本机核对版本与实验数据。缺少材料时暂停，可以在原任务中补交。</small>
       <button type="button" class="text-btn" data-action="clear-file" hidden>恢复默认</button></div></div>
    <div class="field"><h3>03　选择生成方式</h3>
      <div class="choice-pair">
        <label class="choice"><input type="radio" name="mode" value="reviewed" checked><span><b>本地复核</b><small>复用已审核的提取记录和计算图，实际检查模型。无需联网。</small></span></label>
        <label class="choice"><input type="radio" name="mode" value="live"><span><b>重新阅读并生成</b><small>由 Codex CLI 处理公开论文和实验接口。需登录，调用会消耗额度。</small></span></label>
      </div>
      <label class="space"><input type="checkbox" name="fault" value="true"> 注入一个已知错误，演示定位与自动修复</label>
      <small id="fault-hint"></small>
    </div>
    <div class="form-bottom">
      <label><input type="checkbox" name="through" value="review"> 复审后先停下，查看论文依据</label>
      <button class="primary" type="submit">${icon('play')} 创建并运行</button>
    </div>
  </form></div>`
}

export function scope(d){
  const progress=d.progress
  const position={inputs:0,extract:1,review:1,generation:2,verify:3,repair:3,train:4,test:5}
  const current=progress&&['testing','audit','verified'].includes(progress.phase)?5:position[d.stage]??0
  const done=d.status==='completed'
  const blocked=tone(d.status)==='warning'
  const steps=[['材料','检查'],['论文','提取'],['生成','代码'],['独立','验证'],['训练','模型'],['测试','复算']]
  return `<div class="steps" aria-label="任务阶段">${steps.map(([name,tail],i)=>{
    const past=done||i<current||i===current&&['eligible','ready'].includes(d.status)
    const state=past?'past':i===current?(blocked?'blocked':'present'):''
    const label=i===3?'<span class="hide-axis">独立</span>验证':`${name}<span class="step-suffix">${tail}</span>`
    return `${i?`<div class="rule ${i<=current?'done':''}"></div>`:''}<div class="step ${state}" ${i===current?'aria-current="step"':''}><i>${past?icon('check',15):i+1}</i><span>${label}</span></div>`
  }).join('')}</div>`
}

export function next(d){
  if(d.active)return btn('refresh','刷新进度','refresh')
  if(d.status==='completed')return btn('results','查看结果','metric','primary')
  if(d.approved)return btn('train',d.stage==='train'?'恢复训练':'开始 CPU 训练','play','primary')
  if(d.status==='needs_review')return btn('logs','查看原因','info','primary')
  const title=d.status==='waiting_for_input'?'重新检查':d.status==='repair_pending'?'自动修复并复测':d.stage==='review'?'生成并验证':'继续运行'
  return btn('continue',title,'play','primary')
}

export function summary(d){
  const mode=d.mode==='live'?'在线生成':'本地复核'
  const phase=d.progress?.phase
  const info=d.active&&d.stage==='train'?(phase==='testing'?'测试中':phase==='audit'?'独立复算中':'训练中'):undefined
  const fork=d.approved&&!d.fault&&!d.active?btn('challenge','建立错误对照','branch'):''
  const reading=d.input_files?.paper?btn('read-paper','初读论文','manual'):''
  return `<div class="hero"><div><div class="title-line"><h1>${esc(d.title)}</h1>${tag(d.status,info)}</div>
    <div class="flex subtitle"><span>${esc(d.scope)}</span><span>${mode}</span>${d.fault?'<span>受控错例</span>':''}</div>
  </div><div class="control">${reading}${fork}${next(d)}</div></div>${scope(d)}`
}

export function banner(d){
  if(d.issues.length||d.status==='waiting_for_input')return `<div class="panel"><div class="row-title"><h2>补充实验材料</h2>${tag('waiting_for_input')}</div>
     <p class="muted">修正后从当前任务继续。不会用新文件覆盖已有材料。</p>
     ${d.issues.map(issue=>`<div class="issue"><div><b>${esc(issue.reason)}</b><div class="mono">${esc(issue.file)}</div></div>
     <div class="control">${issue.field==='paper'&&d.selected_pdf?btn('local-paper','使用默认论文','file'):''}
     ${['paper','teacher_weights','train_data','test_data','series'].includes(issue.field)?`<label class="btn secondary">${icon('upload')} 选择文件<input type="file" class="hidden" data-file="${esc(issue.field)}"></label>`:''}</div></div>`).join('')}</div>`
  if(['interrupted','needs_review','repair_pending'].includes(d.status))return note(status[d.status],d.status==='interrupted'?'已保留上一次的产物。可以从已保存的阶段继续。':d.message,btn('logs','运行记录','clock'),true)
  if(!d.spec)return note(d.stages[d.stage],d.message)
  if(d.stage==='review'&&!d.active)return note('论文复审已保存','确认来源与设置后，点击“生成并验证”继续。',btn('settings','查看设置','sliders'))
  if(d.active&&d.stage!=='train')return note(d.stages[d.stage],d.message)
  return ''
}
