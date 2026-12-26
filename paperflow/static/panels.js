import {icon,esc,time,num,api,asset,tag,btn,link,status,note} from './ui.js'

const effective=(r,id)=>r?.verification?.mechanisms.find(c=>c.id===id)
export const firstIssue=d=>d.history.find(h=>h.verification?.confirmed?.length)?.verification.confirmed[0]
export const selected=(d,id)=>d.spec?.mechanisms.find(x=>x.id===id)||d.spec?.mechanisms[0]
const shown=(r,item)=>r?.verification?.checks.filter(c=>item.expected_checks.includes(c.check))||[]
const shortNames={scale:'历史统计与还原',tokens:'变量表征与顺序',attention:'注意力作用轴',block:'编码块与残差',forecast:'多步预测',target:'目标类蒸馏',other:'非目标类蒸馏',separate:'蒸馏分量解耦',temperature:'温度与损失尺度',direction:'散度与归约'}
const shortStatus=(d,id)=>{
  const last=effective(d.history.at(-1),id)
  if(!last)return '未检查'
  if(last.status==='passed'&&d.history.some(e=>effective(e,id)?.corroborated))return '已修复'
  return status[last.status]
}
const records=(rows)=>rows.map(x=>`<div class="check-row">${tag(x.status)}<div><div class="mono">${esc(x.check)}</div><p>${esc(x.detail)}</p></div></div>`).join('')

function comparison(d,item){
  if(d.history.length<2||!d.history.some(run=>effective(run,item.id)?.corroborated))return ''
  const first=d.history.find(run=>effective(run,item.id)?.corroborated)
  const latest=d.history.at(-1)
  const checks=effective(first,item.id).independent_failures
  const real=first.verification.control.report
  const observed=real.checks?.find(c=>c.criterion==='real_training_window')?.evidence
  const paired=effective(first,item.id).control_failures[0]
  const gradient=real.oracle?.[paired]
  const observation=paired==='edge_gradient'?
    '前向检查通过，训练时数值扰动与自动微分却不一致。对同一个中间张量单独施加扰动，确认了需要重写的部件。':
    observed?.status==='passed'&&paired==='variable_attention'?
    `预测形状 ${observed.output_shape.join(' × ')} 正确。两组检查都发现注意力没有按变量轴计算，系统只重写了注意力部件。`:
    gradient?.value_passed&&!gradient.gradient_passed?
    `真实批次的 ${paired.toUpperCase()} 数值通过，但学生梯度未通过。程序重新生成蒸馏损失，并复测数值和梯度。`:''
  function snapshot(rev,label){
    const obs=effective(rev,item.id)
    const group=shown(rev,item).filter(c=>checks.includes(c.check))
    if(paired==='edge_gradient')for(const t of rev.verification?.gradients||[]){
      const w=t.whole
      group.push({check:'输入种子 '+t.seed,detail:'自动微分 '+w.analytic.toPrecision(6)+'　数值导数 '+w.fine.toPrecision(6)})
    }
    const kind=obs?.status==='failed'?'bad':obs?.status==='passed'?'good':''
    const measured=rev.verification?.control.report.oracle?.[paired]
    const gradientValue=measured?(measured.gradient_max_abs_error===null?'未收到梯度':'最大梯度差 '+measured.gradient_max_abs_error.toExponential(2)):null
    return `<div class="evidence ${kind}"><div class="row"><h4>${label} · r${rev.revision}</h4>${obs?tag(obs.status):''}</div>
    ${gradientValue?`<span class="number">${esc(gradientValue)}</span><small>真实批次损失　${measured.actual?.toFixed(7)??'未测得'}</small>`:''}
    ${group.map(c=>`<p><span class="mono">${esc(c.check)}</span><br>${esc(c.detail)}</p>`).join('')||'<p>等待复测</p>'}</div>`
  }
  return `<div class="section"><div class="row-title"><h3>修复前后对照</h3>${btn('diff','查看代码差异','source','text-btn')}</div>
    ${observation?`<p class="finding">${esc(observation)}</p>`:''}
    <div class="versions">${snapshot(first,'修复前')}${snapshot(latest,'修复后')}</div></div>`
}

export function mechanisms(d,id){
  if(!d.spec)return ''
  const last=d.history.at(-1)
  const item=selected(d,id)
  const obs=effective(last,item.id)
  const rows=shown(last,item)
  const symbol=last?.symbols[item.id]
  const outcome=shortStatus(d,item.id)
  const all=d.spec.mechanisms
  const control=last?.verification?.control
  return `<div class="grid">
    <section class="left-panel">
      <div class="side-heading row"><span>关键机制</span><small>${all.length} 项</small></div>
      <div class="requirements" aria-label="论文机制">${all.map((m,i)=>{
        const label=shortStatus(d,m.id), ok=['已修复','通过'].includes(label)
        return `<button class="${item.id===m.id?'selected':''}" data-action="requirement" data-id="${m.id}" aria-pressed="${item.id===m.id}"><i class="num">0${i+1}</i><span><strong>${esc(shortNames[m.id]||m.title)}</strong>
          <span class="meta">第 ${m.page} 页 <span class="${ok?'ok':label==='未检查'?'':'caution'}">${icon(label==='已修复'?'wrench':ok?'tick':label==='未检查'?'clock':'info',13)} ${label}</span></span></span></button>`
      }).join('')}</div>
      <div class="left-foot">${btn('review','复审意见与适用范围','manual','text-btn')}</div>
    </section>
    <div>
      <section class="panel">
        <div class="row-title"><div><div class="eyebrow">机制 0${all.indexOf(item)+1}　 /　论文依据</div><h2>${esc(item.title)}</h2></div>
         ${obs?tag(obs.status,outcome):tag('ready','待验证')}</div>
        <div class="prose">${esc(item.claim)}</div>
        <div class="quote"><q>${esc(item.anchor)}</q><div class="quote-actions">${btn('context','核对上下文','','text-btn')}<a class="icon-label" target="_blank" rel="noopener" href="${api(d)}/paper#page=${item.page}">PDF 第 ${item.page} 页 ${icon('external',14)}</a></div></div>
        ${comparison(d,item)}
        <div class="section">
          <div class="row-title"><h3>如何判断实现是否正确</h3><small>阅读阶段提出的检验思路</small></div>
          <p class="muted">${esc(item.counterexample)}</p>
          ${symbol?`<div class="file-link">${btn('code','查看对应实现','source','text-btn')}<span class="mono">${esc(symbol.symbol)} · L${symbol.first}–${symbol.last}</span></div>`:''}
          ${last?.verification?`<details data-block="checks" ${!comparison(d,item)&&rows.length?'open':''}><summary>本项实测证据　${rows.filter(c=>c.status==='passed').length} / ${item.expected_checks.length} 通过</summary>
              ${records(rows)}${item.expected_checks.filter(k=>!rows.some(c=>c.check===k)).map(k=>`<div class="check-row">${tag('inconclusive')}<span>${esc(k)} · 缺少观测</span></div>`).join('')}</details>`:''}
        </div>
      </section>
      ${control?`<section class="panel"><div class="row"><h3>训练前检查</h3>${tag(last.verification.decision==='pass'?'passed':'inconclusive',last.verification.decision==='pass'?'可进入训练':'暂停训练')}</div>
      ${pathDetails(last.verification,d)}
      <details data-block="all"><summary>独立验证器　${last.verification.checks.filter(c=>c.status==='passed').length} / ${new Set(all.flatMap(x=>x.expected_checks)).size} 通过</summary>${records(last.verification.checks)}</details>
      <details data-block="controls"><summary>真实小批次与对照检查　${control.checks.filter(c=>c.status==='passed').length} / ${control.checks.length} 通过</summary>
      ${records(control.checks)}${link(asset(d,'r'+last.revision+'.checks.json'),'下载完整检查记录','download','text-btn')}</details></section>`:''}
    </div></div>`
}

function pathDetails(r,d){
  if(!r?.gradient_check)return ''
  const g=r.gradient_check
  const data=r.gradients.map(t=>{
    const w=t.whole
    const lines=t.local.map(m=>'局部 '+m.edge[0]+' · 第 '+(m.edge[1]+1)+' 步 · 自动微分 '+m.analytic.toPrecision(5)+'，数值导数 '+m.fine.toPrecision(5))
    return {status:w.status, check:'输入种子 '+t.seed,detail:['自动微分 '+w.analytic.toPrecision(6)+'，两种步长的数值导数为 '+w.coarse.toPrecision(6)+' 和 '+w.fine.toPrecision(6),...lines].join('。')}
  })
  const patch=r.path_patch
  const prior=d.history.filter(h=>h.revision<r.revision&&h.verification?.gradient_check?.status==='failed').map(h=>{
    const failed=h.verification
    const plan=failed.path_patch
    const changes=plan?.rounds?.flatMap(round=>Object.entries(round.removed).map(([part,steps])=>
        part+' 第 '+steps.map(i=>i+1).join('、')+' 步')).join('，')
    const action=changes?'局部重连 · '+changes:'重新生成或替换相关计算部件'
    const data=failed.gradients.map(t=>({status:t.whole.status,check:'修复前 · 输入种子 '+t.seed,
      detail:'自动微分 '+t.whole.analytic.toPrecision(6)+'，数值导数 '+t.whole.fine.toPrecision(6)+'。局部证据涉及 '+failed.gradient_check.parts.join('、')+'。'}))
    return `<div class="section"><h4>修复前 r${h.revision}　${tag('failed')}</h4><p>${esc(action)}</p>
       ${records(data)}${link(asset(d,'r'+h.revision+'.checks.json'),'查看修复前的数值记录','download','text-btn')}</div>`
  }).join('')
  const repair=patch?`<p>局部重连 · ${patch.rounds.length} 轮干预 · ${patch.status==='ready'?'候选梯度已恢复，仍须完整复测':'证据不足，暂停更改'}。只允许删除已验证的梯度断点。</p>`:''
  return `<details data-block="gradients"><summary>训练梯度核对　${tag(g.status)}</summary>${repair}
    <p class="muted">固定每次前向计算的随机性，改变可训练参数或学生输入。若两种步长和两组输入均确认差异，再结合局部干预定位。</p>
    ${prior}${prior?`<h4 class="section">修复后 r${r.revision}　${tag(g.status)}</h4>`:''}${records(data)}</details>`
}

export function sources(d,which){
  if(!d.history.length)return note('尚未生成代码','规格复审通过后即可生成实现。')
  const last=d.history.at(-1)
  const name=which||'r'+last.revision+'.py'
  const pairs=d.history.flatMap(e=>[[`r${e.revision}.py`,`源码 r${e.revision}`],...(e.revision?[[`r${e.revision}.diff`,`改动 r${e.revision}`]]:[])])
  return `<div class="box code-view"><div class="row code-title">
    <div class="segment">${pairs.map(([f,title])=>btn('file',title,'',name===f?'selected':'',`data-file="${f}"`)).join('')}</div>
    <div class="flex"><span class="mono">${esc(d.files[name]?.slice(0,12))}</span>${link(asset(d,name),'下载','download','text-btn')}</div>
  </div><div class="code" id="source-code" data-filename="${name}" tabindex="0">　正在读取已核对的源码…</div></div>
  <div class="panel"><div class="row-title"><h3>实现来源</h3>${btn('settings','实验设置','sliders','text-btn')}</div>
  <p>${d.profile==='dkd'?'复用已审核的教师、学生网络，计算图生成 TCKD 与 NCKD。':'复用已审核的模型骨架，计算图生成注意力、编码块和预测路径。'}每次修复只替换有独立证据的部件，保留之前的源码和检查结果。</p>
  <div class="files space">${d.history.map(r=>link(asset(d,'r'+r.revision+'.json'),'计算图 r'+r.revision)).join('')}</div></div>`
}

function metric(title,value,desc,primary=false){
  return `<div class="metric ${primary?'main':''}"><span class="muted">${esc(title)}</span><strong>${esc(value)}</strong><small>${esc(desc)}</small></div>`
}

export function results(d){
  const p=d.progress, r=d.result, traffic=d.profile==='itransformer'
  const scope=d.profile_info.config
  const mode=traffic?'MSE':'Top-1'
  const caption=traffic?'按训练集统计量标准化':'最后一轮权重 · 100 类'
  const total=r?.epochs||scope.epochs
  const phase={start:'准备训练',training:'训练中',validation:'验证中',testing:'测试中',audit:'独立复算中',verified:'已完成'}
  const state=p&&d.active?phase[p.phase]:status[d.status]
  const pct=p?Math.min(100,p.fraction*100):0
  const testScore=r?(traffic?r.value.toFixed(10):r.value.toFixed(2)+'%'):'—'
  const cells=metric('测试 '+mode,testScore,r?'独立复算通过 · '+caption:'完整测试和独立复算后显示',true)+
    metric(traffic?'训练轮次':'参数更新',traffic?`${p?.epochs?.length||0} / ${total}`:`${num(p?.updates||0)} / ${num(p?.total_updates||Math.ceil(50000/d.spec.local_choices.step.batch_size)*total)}`,
      traffic?'每轮覆盖 12,089 个训练窗口':`当前轮覆盖 ${num(p?.samples||0)} / 50,000 张图片`)+
    metric(traffic?'最佳验证 MSE':'测试答对数',traffic?(p?.epochs?.length?Math.min(...p.epochs.map(e=>e.val.mse)).toFixed(6):'—'):(r?num(r.audit.correct)+' / '+num(r.test_count):'—'),
      traffic?(r?'已选第 '+r.audit.best_epoch+' 轮的权重':'按验证集误差选取权重'):'按全部 10,000 个预测复算')
  let log=''
  if(p?.epochs?.length&&traffic){
    log=`<div class="panel"><div class="row-title"><h3>逐轮训练与验证</h3><small>验证误差越小越好</small></div><div class="table-scroll"><table><thead><tr><th>轮次</th><th>训练窗口</th><th>训练 MSE</th><th>验证 MSE</th><th>验证窗口</th></tr></thead><tbody>
    ${p.epochs.map(e=>`<tr><td>第 ${e.epoch} 轮</td><td>${num(e.train_windows)}</td><td>${e.train_mse.toFixed(6)}</td><td>${e.val.mse.toFixed(6)} <i class="epoch-bar" style="width:${Math.min(140,e.val.mse*175)}px"></i></td><td>${num(e.val.windows)}</td></tr>`).join('')}
    </tbody></table></div></div>`
  }else if(p?.history?.length&&!traffic){
    log=`<div class="panel"><div class="row-title"><h3>训练断点</h3><small>最近 8 条更新</small></div><div class="table-scroll"><table><thead><tr><th>轮次</th><th>参数更新</th><th>样本数</th><th>累计训练用时</th></tr></thead><tbody>
    ${p.history.slice(-8).reverse().map(h=>`<tr><td>${h.epoch}</td><td>${num(h.updates)}</td><td>${num(h.samples)}</td><td>${num(h.seconds,1)} 秒</td></tr>`).join('')}
    </tbody></table></div></div>`
  }
  const audit=r?`<div class="panel"><div class="row-title"><h3>独立复算</h3>${link(asset(d,'result.json'),'下载指标','download','text-btn')}</div>
  <p>${traffic?`按原始 CSV 重建测试真值，逐项核对 ${num(r.audit.test_windows)} 个窗口 × 96 个预测步 × 862 个变量。共 ${num(r.test_count)} 个预测值。重算 MSE 与训练记录的绝对差为 ${r.audit.absolute_mse_difference.toExponential(2)}。`:`教师权重保持不变，学生参数已更新。重新读取学生权重，对 ${num(r.audit.replayed_rows)} 张测试图片重放，分类分数最大绝对差为 ${r.audit.logits_max_abs.toExponential(2)}。`}</p>
  <div class="quote"><span>训练源码 · r${d.revision}</span><span class="mono">${esc(r.model_sha256.slice(0,16))}</span>${btn('code','查看源码','source','text-btn')}</div></div>`:''
  return `<div class="metrics">${cells}</div>
  <div class="panel"><div class="row-title"><h3>${p?'训练进度':'等待启动训练'}</h3><span class="muted">${esc(state)} · ${pct.toFixed(1)}%</span></div>
    <div class="progress" role="progressbar" aria-valuenow="${pct.toFixed(0)}" aria-valuemin="0" aria-valuemax="100" aria-label="训练进度"><div style="width:${pct}%"></div></div>
    <p class="muted">${esc(d.scope)}。${traffic?'每个训练窗口采样 172 个变量，验证和测试使用全部 862 个变量。':'本轮使用完整训练和测试集，训练 1 轮。'}课程正式评分未执行。</p>
    ${p?.attempt>1?`<small>当前为训练尝试 ${p.attempt}，先前尝试保留在本地。</small>`:''}</div>${audit}${log}`
}

export function logs(d){
  const calls=d.calls
  const label={extract:'提取',review:'复审',generation:'生成',repair:'修复'}
  const name=e=>({live:'新生成',live_repair:'在线修复',reviewed:'本地复核',controlled_negative:'受控错例',reviewed_replacement:'本地替换',path_repair:'梯度重连'})[e.origin]||''
  return `<div class="panel"><div class="row-title"><h3>运行时间线</h3><span class="mono">${esc(d.id)}</span></div>
    ${d.parent?note('沿用对照任务的已核对规格','本次单独记录错误注入、修复与后续运行。',link('#'+d.parent.id,'查看对照','branch','text-btn')):''}
    <div class="timeline">${d.events.slice().reverse().map(e=>`<time>${time(e.time)}</time><article><h4>${esc(d.stages[e.stage])} ${e.revision!=null?'· r'+e.revision:''} <small>${esc(name(e))}</small></h4><p>${esc(e.message)}</p></article>`).join('')}</div></div>
    <div class="panel"><div class="row-title"><h3>模型调用</h3><small>本任务共 ${calls.length} 次，包含失败和重试</small></div>
      ${calls.length?`<div class="table-scroll"><table><thead><tr><th>阶段</th><th>状态</th><th>输入 Token</th><th>输出 Token</th><th>调用编号</th></tr></thead><tbody>
      ${calls.map(c=>`<tr><td>${esc(label[c.stage]||c.stage)}</td><td>${esc(({completed:'完成',failed:'失败',started:'已启动'})[c.status]||c.status)}</td><td>${num(c.usage?.input_tokens)}</td><td>${num(c.usage?.output_tokens)}</td><td class="mono">${esc(c.attempt_id)}</td></tr>`).join('')}</tbody></table></div><small>CLI 未提供货币账单时费用留空。</small>`:'<p class="muted">该任务尚无在线模型调用。</p>'}
    </div>
    <div class="panel"><div class="row-title"><h3>可下载产物</h3><small>文件名与 SHA-256 前 10 位</small></div>
      <div class="files">${Object.entries(d.files).map(([file,sha])=>`<a href="${asset(d,file)}" title="${sha}">${icon('download',14)} <span>${esc(file)}</span> <small>${esc(sha.slice(0,10))}</small></a>`).join('')}</div>
      <p class="small space">模型原始请求、数据、权重和预测数组保存在本机。测试记录中的文件指纹可用于核验。</p>
      ${d.approved&&!d.active?link(api(d)+'/kit','下载独立 CPU 复现包','download','text-btn'):''}
    </div>`
}
