import {esc,icon,asset,api,code,link,btn,status,tone,form,summary,banner} from './ui.js'
import {qualityPage} from './quality.js'
import {openReading} from './reading.js'
import {mechanisms,sources,results,logs,selected,firstIssue} from './panels.js'

const el=s=>document.querySelector(s)
const state={desk:null,job:null,tab:'evidence',id:null,which:null,focus:null,seq:0,posting:false}
const dialog=el('#dialog')
let toastTimer
function toast(message){
  el('#toast').textContent=message
  el('#toast').hidden=false
  clearTimeout(toastTimer)
  toastTimer=setTimeout(()=>el('#toast').hidden=true,5200)
}
function show(title,body,footer=''){
  el('#dialog-content').innerHTML=`<div class="row-title"><h2>${esc(title)}</h2>${btn('close','','close','square','aria-label="关闭"')}</div>
    <div class="dialog-body">${body}</div>${footer?`<div class="form-bottom">${btn('close','取消','', 'secondary')}${footer}</div>`:''}`
  if(!dialog.open)dialog.showModal()
}
async function get(url,options={}){
  const reply=await fetch(url,{...options,cache:'no-store'})
  if(!reply.ok){
    const message=(await reply.json().catch(()=>null))?.detail
    throw new Error(typeof message==='string'?message:'请求未完成，请刷新后重试')
  }
  return reply
}
async function post(path,data){
  if(state.posting)return
  state.posting=true
  document.querySelectorAll('button[type=submit]').forEach(b=>b.disabled=true)
  try{
    const req=await get(path,{method:'POST',body:data,headers:{'X-PaperFlow':state.desk.token}})
    const response=await req.json()
    if(dialog.open)dialog.close()
    if(location.hash==='#'+response.id)await refresh(true)
    else location.hash=response.id
  }catch(e){toast(e.message)}
  finally{
    state.posting=false
    document.querySelectorAll('button[type=submit]').forEach(b=>b.disabled=false)
  }
}
function move(command){
  const data=new FormData()
  data.set('command',command)
  return post(api(state.job)+'/action',data)
}
function updateSidebar(name){
  const nav=el('#quality-nav')
  if(name.startsWith('research/quality'))nav.setAttribute('aria-current','page')
  else nav.removeAttribute('aria-current')
  const tasks=state.desk.tasks
  el('#count').textContent=tasks.length
  el('#tasks').innerHTML=tasks.map(t=>`<a class="task-row ${t.id===name?'selected':''}" href="#${esc(t.id)}" ${t.id===name?'aria-current="page"':''}>
    <div class="row"><b>${esc(t.title)}</b><i class="dot ${tone(t.status)}"></i></div>
    <span class="task-id">${esc(t.id)}</span>
    <div class="flex task-note"><span>${esc(status[t.status]||t.status)}</span><span>${t.fault?'错例对照':t.mode==='live'?'在线生成':'本地复核'}</span></div>
  </a>`).join('')||'<p class="small pad">创建任务后，可在这里返回查看进度。</p>'
}
function updateHeader(d){
  el('#crumb').innerHTML=`<button class="square" id="menubtn" data-action="menu" aria-label="打开任务列表">${icon('menu',20)}</button>
    <span class="muted hide-small">复现工作台</span><span class="slash hide-small">/</span><span class="${d?'mono':''}">${esc(d?.id||'新建任务')}</span>`
  el('#utilities').innerHTML=d?`${btn('settings','实验设置','sliders','text-btn hide-small')}
    ${d.approved&&!d.active?link(api(d)+'/kit','复现包','download','secondary hide-small'):''}
    ${link(api(d)+'/report','导出报告')}`:btn('help','使用指南','manual','text-btn')
  document.title=(d?d.title:'新建复现任务')+' · Paper2Agent'
}
function setupForm(){
  const form=el('#new-form')
  const drop=el('#drop')
  const input=form.elements.paper
  const change=()=>{
    const profile=state.desk.profiles.find(p=>p.key===form.elements.profile.value)
    el('#expected-files').innerHTML=`<details><summary>查看所需材料与实验范围</summary><p>${Object.values(profile.inputs).map(f=>esc(f)).join('<br>')}</p>
    <a class="text-btn icon-label" href="${esc(profile.paper)}" target="_blank" rel="noopener">原始论文 ${icon('external',14)}</a></details>`
    const file=input.files?.[0]
    el('#pdf-name').textContent=file?.name||'默认使用任务卡中的论文'
    el('[data-action=clear-file]').hidden=!file
    el('#fault-hint').textContent=form.elements.fault.checked?
      (profile.key==='dkd'?'将切断非目标类蒸馏的学生梯度。':'将交换注意力头和变量轴。')+
      (form.elements.mode.value==='live'?'重新生成出错部件后完整复测。':'用已核对的部件替换并完整复测。'):''
  }
  form.addEventListener('change',change)
  for(const event of ['dragenter','dragover'])drop.addEventListener(event,e=>{e.preventDefault();drop.classList.add('dragover')})
  drop.addEventListener('dragleave',()=>drop.classList.remove('dragover'))
  drop.addEventListener('drop',e=>{
    e.preventDefault()
    drop.classList.remove('dragover')
    if(e.dataTransfer.files.length!==1)return toast('一次请选择一份 PDF')
    input.files=e.dataTransfer.files
    change()
  })
  form.addEventListener('submit',e=>{
    e.preventDefault()
    if(input.files[0]?.size>32*1024*1024)return toast('请选择小于 32 MiB 的 PDF')
    const data=new FormData(form)
    if(!input.files?.length)data.delete('paper')
    post('/api/tasks',data)
  })
  change()
}

function render(d,keep=false){
  const tabs=[['evidence','论文机制','manual',d.spec?.mechanisms.length],['code','实现代码','source'],
    ['results','训练与测试','metric'],['logs','运行记录','clock']]
  if(!d.spec&&state.tab!=='logs')state.tab='evidence'
  if(state.tab==='code'&&!d.history.length)state.tab='evidence'
  const opened=keep?[...document.querySelectorAll('details[data-block]')].map(e=>[e.dataset.block,e.open]):[]
  const position=keep?window.scrollY:null
  const contents=state.tab==='code'?sources(d,state.which):state.tab==='logs'?logs(d):state.tab==='results'?results(d):mechanisms(d,state.id)
  const bar=tabs.filter(([id])=>d.spec||id==='logs').map(([id,label,ico,n])=>`<button role="tab" aria-selected="${id===state.tab}" data-action="tab" data-tab="${id}">${icon(ico,17)}${label}${n?`<b>${n}</b>`:''}</button>`).join('')
  el('#view').innerHTML=summary(d)+banner(d)+(d.spec||state.tab==='logs'?`<div role="tablist" class="tabs">${bar}</div>`:'')+contents
  const list=el('.requirements'), selectedButton=el('.requirements .selected')
  if(list&&selectedButton&&list.scrollWidth>list.clientWidth){
    list.scrollLeft+=selectedButton.getBoundingClientRect().left-list.getBoundingClientRect().left-12
  }
  for(const [name,open] of opened){
    const entry=el('details[data-block="'+name+'"]')
    if(entry)entry.open=open
  }
  if(state.tab==='code')loadCode(d).catch(e=>toast(e.message))
  if(position!=null)window.scrollTo(0,position)
}
function evidenceBrowser(d,context,names){
  const area=el('#dialog-content [data-passage-browser]')
  if(!area||!context.orders||!context.previews)return
  const methods=Object.keys(context.orders).filter(k=>Object.hasOwn(names,k))
  const topics=['核心机制','输入与输出','训练目标','实验设置','数据划分与评测']
  const method=area.querySelector('[data-ranking]')
  const question=area.querySelector('[data-prompt]')
  const row=area.querySelector('[data-ranked-passages]')
  for(const [title,keys] of [['全文查找','ADBC'],['按章节核对','IHKJ'],['去重与融合','WGEF']]){
    const group=document.createElement('optgroup')
    group.label=title
    for(const key of keys)if(methods.includes(key))group.append(new Option(names[key],key))
    if(group.children.length)method.append(group)
  }
  topics.forEach((v,i)=>question.add(new Option('问题 '+(i+1)+' · '+v,String(i))))
  method.value=methods.includes('D')?'D':'A'
  function choose(){
    const q=Number(question.value)
    const entries=context.orders[method.value][q]
    const original=context.orders.A[q]
    const parts=entries.map((id,j)=>{
      const p=context.previews[id]
      const rank=original.indexOf(id)
      const note=method.value==='A'?'':rank!==-1?'关键词第 '+(rank+1)+' 段':'关键词前三段以外'
      const section=({method:'方法章',experiment:'实验章'})[p.section]
      return '<li tabindex="-1"><div><a target="_blank" rel="noopener" href="'+api(d)+'/paper#page='+p.page+'">第 '+(j+1)+' 段 · PDF 第 '+p.page+' 页</a><small>'+[section,note].filter(Boolean).join(' · ')+'</small></div>'+
        '<p lang="en">'+esc(p.prefix)+(p.match?'<mark>'+esc(p.match)+'</mark>':'')+esc(p.suffix)+'</p></li>'
    }).join('')
    const helper=method.value==='J'?'按章节等距选取，用于浏览正文。段落未按问题相关性排序。':
      'IHK'.includes(method.value)?'前 3 问优先找方法，后 2 问优先找实验。位置不足时补入全文候选。':''
    row.innerHTML='<p lang="en">'+esc(context.questions[q])+'</p>'+(helper?'<small>'+helper+'</small>':'')+'<ol>'+parts+'</ol>'
  }
  question.addEventListener('change',choose)
  method.addEventListener('change',choose)
  for(const link of document.querySelectorAll('#dialog-content [data-slot-link]')){
    link.addEventListener('click',()=>{
      method.value=link.dataset.slotLink
      question.value=link.dataset.question
      area.open=true
      choose()
      const found=row.querySelectorAll('li')[Number(link.dataset.index)]
      found?.focus({preventScroll:true})
      found?.scrollIntoView({block:'center'})
    })
  }
  choose()
  area.hidden=false
}
async function openContext(d){
  const item=selected(d,state.id)
  if(!item)return
  const label='第 '+item.page+' 页 · '+item.title
  show(label,'<p data-wait-context>正在本机核对 PDF 版本和原文位置…</p>')
  const pending=el('[data-wait-context]')
  try{
    const context=await(await get(api(d)+'/evidence/'+encodeURIComponent(item.id))).json()
    if(!dialog.open||!pending.isConnected||state.job?.id!==d.id||context.id!==item.id)return
    const t=context.text
    const titles={A:'关键词',B:'前 12 段重排',C:'全文重排',D:'学习排序',E:'名次融合',F:'融合后去重',G:'学习后去重',
      W:'关键词去重',H:'分章学习排序',I:'分章关键词',J:'分章等距浏览',K:'全文首段加分章'}
    const rows=keys=>[...keys].filter(k=>context.matches[k]).map(k=>{
      const matches=context.matches[k].map(([q,r])=>'<button type="button" class="text-btn" data-slot-link="'+k+'" data-question="'+(q-1)+'" data-index="'+(r-1)+'" aria-label="'+titles[k]+'，问题 '+q+'，第 '+r+' 段">问题 '+q+' · 第 '+r+' 段</button>').join(' ')
      return '<div><span>'+esc(titles[k])+'</span><b>'+(matches||'未展示')+'</b></div>'
    }).join('')
    const extra=context.cache==='verified_inputs'?'关键词和章节在本机重算，学习得分来自同一份 PDF 的冻结记录。':'当前只显示可在本机直接计算的选项。'
    const alternate=rows('BCWGEFKJ')
    const caution=context.in_any_window?'即使某种排序没有展示这条短语，也应以对应页的完整论述为准。':'原文短语横跨窗口或不在单一切片内。请直接核对 PDF。'
    const qs=context.questions.map(q=>'<li>'+esc(q)+'</li>').join('')
    show(label,'<h3>核对论文中的说法</h3><p>'+esc(item.claim)+'</p>'+
      '<blockquote class="context-source" lang="en">'+esc(t.prefix)+'<mark>'+esc(t.match)+'</mark>'+esc(t.suffix)+'</blockquote>'+
      '<p>本页匹配 '+t.occurrences+' 处，显示首处附近的文字。公式排版请查看 <a target="_blank" rel="noopener" href="'+api(d)+'/paper#page='+context.page+'">PDF 第 '+context.page+' 页</a>。</p>'+
      '<h3>哪些方式找到了这条短语？</h3><p>每题展示三段，点击位置可查看原文。'+extra+'</p><div class="context-ranks">'+rows('ADIH')+'</div>'+
      (alternate?'<details class="context-queries"><summary>查看其他排序与浏览方式</summary><div class="context-ranks">'+alternate+'</div></details>':'')+
      '<details hidden class="context-queries" data-passage-browser><summary>逐题查看检索到的原文</summary>'+
      '<div class="context-picks"><label>要核对的问题<select data-prompt></select></label><label>排序方式<select data-ranking></select></label></div>'+
      '<div data-ranked-passages aria-live="polite"></div></details>'+
      '<details class="context-queries"><summary>查看五个检索问题</summary><ol lang="en">'+qs+'</ol></details>'+
      '<p>'+caution+' 文字命中不能证明代码实现正确。</p>')
    evidenceBrowser(d,context,titles)
  }catch(e){
    if(dialog.open&&pending.isConnected)show(label,'<p>'+esc(e.message)+'</p>')
  }
}
async function loadCode(d){
  const box=el('#source-code')
  if(!box)return
  const file=box.dataset.filename
  const response=await get(asset(d,file)+'?inline=true')
  const text=await response.text()
  if(box!==el('#source-code'))return
  const run=d.history.find(h=>file==='r'+h.revision+'.py')
  const range=run?.symbols[state.focus]
  box.innerHTML=code(text,range,file.endsWith('.diff'))
  if(range)box.scrollTop=Math.max(0,(range.first-3)*parseFloat(getComputedStyle(box).lineHeight))
}
function openTab(name,{file=null,focus=null}={}){
  state.tab=name
  state.which=file
  state.focus=focus
  render(state.job)
  if(window.scrollY>220)el('.tabs')?.scrollIntoView({block:'start'})
}

async function refresh(force=false){
  const seq=++state.seq
  const list=await(await get('/api/desk')).json()
  if(seq!==state.seq)return
  state.desk=list
  let name=location.hash.slice(1)
  if(!name){
    name=list.tasks[0]?.id||'new'
    history.replaceState(null,'','#'+name)
  }
  updateSidebar(name)
  if(/^research\/quality(?:\/(?:agent|transfer|retrieval|traffic(?:\/202[678]-(?:32|128|256)-(?:constant|late))?|dkd))?$/.test(name)){
    const data=await(await get('/api/quality')).json()
    if(seq!==state.seq||location.hash!=='#'+name)return
    const tab=name.split('/')[2]||'agent'
    const signature=name+JSON.stringify(data)
    if(!force&&el('#quality-view')&&state.quality===signature)return
    const changed=state.tab!==tab||!el('#quality-view')
    Object.assign(state,{job:null,tab,which:null,id:null,quality:signature,focus:null})
    updateHeader(null)
    el('#crumb span:last-child').textContent='质量对照实验'
    document.title='质量对照实验 · Paper2Agent'
    const focus=document.activeElement?.closest('#quality-view a')?.hash
    el('#view').innerHTML=qualityPage(data,tab,list.tasks,name.split('/')[3])
    if(changed)window.scrollTo(0,0)
    if(focus&&!changed)Array.from(document.querySelectorAll('#quality-view a')).find(a=>a.hash===focus)?.focus({preventScroll:true})
    return
  }
  if(name==='new'){
    if(force||!el('#new-form')){
      Object.assign(state,{job:null,tab:'evidence',which:null,focus:null,id:null})
      updateHeader(null)
      el('#view').innerHTML=form(list.profiles)
      setupForm()
    }
    return
  }
  const d=await(await get('/api/tasks/'+encodeURIComponent(name))).json()
  if(seq!==state.seq||location.hash!=='#'+name)return
  const switching=d.id!==state.job?.id
  const changed=switching||JSON.stringify(state.job)!==JSON.stringify(d)
  if(switching){
    Object.assign(state,{tab:'evidence',which:null,focus:null,id:firstIssue(d)||d.spec?.mechanisms[0]?.id||null})
    window.scrollTo(0,0)
  }else if(!state.id||(!state.job.history.some(h=>h.verification)&&firstIssue(d)))state.id=firstIssue(d)||d.spec?.mechanisms[0]?.id
  const prev=state.job
  state.job=d
  if(force||changed){
    updateHeader(d)
    if(!switching&&!force&&state.tab==='code'&&prev?.status===d.status&&prev?.revision===d.revision)return
    render(d,!switching&&!force)
  }
}
function reload(force=false){refresh(force).catch(e=>{
  toast(e.message)
  if(!state.job&&!el('#new-form'))el('#view').innerHTML=`<div class="panel"><h3>任务暂时不可用</h3><p>${esc(e.message)}</p>${btn('new','新建任务','plus')}</div>`
})}

document.addEventListener('click',event=>{
  const a=event.target.closest('a')
  if(a?.hash)el('#layout').classList.remove('open')
  const item=event.target.closest('[data-action]')
  if(!item)return
  const action=item.dataset.action
  const d=state.job
  if(action==='new'){el('#layout').classList.remove('open');location.hash='new'}
  if(action==='menu')el('#layout').classList.toggle('open')
  if(action==='refresh')reload(true)
  if(action==='tab')openTab(item.dataset.tab)
  if(action==='requirement'){
    state.id=item.dataset.id
    render(d)
    el('.requirements button.selected')?.scrollIntoView({block:'nearest',inline:'nearest'})
  }
  if(action==='code')openTab('code',{focus:selected(d,state.id)?.id})
  if(action==='results'||action==='logs')openTab(action)
  if(action==='diff')openTab('code',{file:'r'+d.revision+'.diff'})
  if(action==='file')openTab('code',{file:item.dataset.file})
  if(action==='continue')move('continue')
  if(action==='train'){
    const detail=d.profile==='itransformer'?'预计需要至少 1.3 GB 可用空间。训练中断会保留记录，重新启动该次训练。':'共 782 次更新，定期保存断点。中断后可从最近一次有效更新继续。'
    show('确认 CPU 训练',`<p>${esc(d.title)} · ${esc(d.scope)}</p><p>将使用已核对的 r${d.revision} 源码。${detail}关闭浏览器不影响本地服务中的任务。</p>`,btn('confirm-train','确认启动','play','primary'))
  }
  if(action==='confirm-train'){dialog.close();move('train')}
  if(action==='challenge'){
    show('创建一份带错实现',`<p>复用已核对的规格和程序。原任务保留，独立对照会重新执行全部检查。</p>
      <label for="case-kind">选择要验证的错误</label><select id="case-kind">
      <option value="challenge">${d.profile==='dkd'?'截断 NCKD 输出梯度':'对调注意力头和变量轴'}</option>
      <option value="gradient">${d.profile==='dkd'?'截断学生目标类别的一条梯度路径':'截断查询分支的梯度，保持前向数值不变'}</option></select>
      <p>检查发现错误后会暂停，便于查看修复依据。${d.mode==='live'?'继续修复会调用 Codex CLI。':'继续时在本地替换部件，无需调用模型。'}</p>`,btn('confirm-fork','创建对照','branch','primary'))
  }
  if(action==='confirm-fork'){const kind=el('#case-kind').value;dialog.close();move(kind)}
  if(action==='close')dialog.close()
  if(action==='context'&&d)openContext(d)
  if(action==='read-paper'&&d&&location.hash==='#'+d.id)
    openReading(d,show,get,()=>location.hash==='#'+d.id?state.job?.id:null)
  if(action==='clear-file'){const p=el('[name=paper]');p.value='';p.dispatchEvent(new Event('change',{bubbles:true}))}
  if(action==='local-paper'){const data=new FormData();data.set('field','paper');post(api(d)+'/material',data)}
  if(action==='settings'){
    show('任务与本机设置',`<p>${esc(d.scope)}</p><h3>实验目标 · 任务卡</h3><pre>${esc(JSON.stringify(d.profile_info.experiment,null,2))}</pre>
      <h3>本机配置</h3><pre>${esc(JSON.stringify(d.spec?.local_choices||d.profile_info.config,null,2))}</pre>
      <h3>材料指纹</h3><pre>${esc(Object.values(d.input_files||{}).map(x=>x.file+'\n'+x.sha256).join('\n\n')||'材料核对完成后显示。')}</pre>`)
  }
  if(action==='review')show('规格复审与适用范围',`<h3>${d.spec.origin==='live'?'独立上下文复审':'历史记录核对'}</h3><p>${esc(d.spec.review)}</p><h3>本次边界</h3><p>${esc(d.spec.verifier_scope)}</p><p>${esc(d.spec.limitations)}</p>
    <p>原文短语用于定位证据。独立验证程序来自此前审核过的版本，实际检查可能与提取时提出的反例不同。</p>${link(asset(d,'spec.json'),'下载规格')}`)
  if(action==='help')show('使用指南',`<h3>1　选择实验</h3><p>支持两张已审核的任务卡。选择本地复核可离线执行，重新生成会调用已登录的 Codex CLI。程序先核对材料和版本。</p>
    <h3>2　查看机制与实现</h3><p>点击机制查看论文页码、实现和实测证据。研究阶段生成的独立验证器与真实小批次分别检查同一份代码。任何待核项都会阻止训练。</p>
    <h3>3　试一次错误对照</h3><p>在正常任务通过检查后，点击“建立错误对照”。系统会保留正常版本，另建任务注入错误。检查结束后点击“自动修复并复测”。只有一致的错误证据可触发修复，最多两次。</p>
    <h3>4　训练与交付</h3><p>明确启动 CPU 训练后，在“训练与测试”查看进展。页面刷新不影响任务。中断后回到对应记录继续。当前验证范围不包含论文全规模或课程正式评分。</p>`)
})
document.addEventListener('change',e=>{
  const item=e.target
  if(!item.dataset.file||!item.files?.[0])return
  const data=new FormData()
  data.append('field',item.dataset.file)
  data.append('file',item.files[0])
  post(api(state.job)+'/material',data)
})
el('#new-task').innerHTML=icon('plus',18)+' 新建复现任务'
el('#quality-nav').innerHTML=icon('sliders',16)+' 质量对照实验'
el('#help').innerHTML=icon('manual',17)+' 使用指南'
window.addEventListener('hashchange',()=>{
  // A PDF or a pending request belongs to the previous task.
  if(dialog.open)dialog.close()
  reload(true)
})
document.addEventListener('visibilitychange',()=>{if(!document.hidden)reload()})
setInterval(()=>{if(!document.hidden&&!state.posting)reload()},4000)
reload(true)
