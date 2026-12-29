import {esc,icon} from './ui.js'

const tabs=[['agent','验证与修复'],['transfer','跨论文诊断'],['retrieval','论文检索'],['traffic','Traffic 预测'],['dkd','DKD 分类']]
const labels={cut:'梯度断路',forward:'前向错误',control:'正确对照',permutation:'交换投影'}
const n=(x,d=5)=>Number.isFinite(x)?x.toFixed(d):'—'
const pct=(x)=>Number.isFinite(x)?n(x,2)+'%':'—'
const ratio=(x,y)=>y?x+' / '+y:'—'
const numeral=x=>x.toLocaleString('en-US')
const finish=(x,total)=>`<div class="q-track" role="progressbar" aria-valuemin="0" aria-valuemax="${total}" aria-valuenow="${x}"><i style="width:${Math.min(100,100*x/total)}%"></i></div>`
const panel=(title,info,body)=>`<section class="q-card"><div class="q-bar"><h2>${title}</h2><span>${info}</span></div>${body}</section>`
const table=(heads,rows)=>`<div class="q-scroll" tabindex="0"><table><thead><tr>${heads.map(x=>`<th scope="col">${x}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((v,i)=>i?`<td>${v}</td>`:`<th scope="row">${v}</th>`).join('')}</tr>`).join('')}</tbody></table></div>`
const stats=items=>`<div class="q-stats">${items.map(([h,x,f])=>`<div><span>${h}</span><b>${x}</b><small>${f}</small></div>`).join('')}</div>`
const note=text=>`<p class="q-foot">${text}</p>`
const label=(curve)=>'D'+curve.width+' · '+(curve.schedule==='late'?'后期减半':'恒定')
const local=(names,tasks)=>names.filter(([id])=>tasks.some(t=>t.id===id)).map(([id,title])=>`<a href="#${id}">${title} ${icon('arrow',15)}</a>`).join('')
const section=(title,explanation,content)=>`<div class="q-intro"><h1>${title}</h1><p>${explanation}</p></div>${content}`

const courseLevels=[['mixed','Mixed-Level','综合对齐',20],['paper','Paper-Level','论文对齐',20],['code','Code-Level','代码对齐',25]]
const courseName=(a,i)=>(i+1)+' · '+(a.profile==='itransformer'?'iTransformer':'DKD')
const courseScore=x=>Number.isFinite(x)?String(x):'—'

function courseReview(a,i){
  const usage=[['复现',a.system_usage],['外评',a.judge_usage]].flatMap(([name,x])=>x?[
    [name,numeral(x.calls),numeral(x.failed),numeral(x.input_tokens),numeral(x.output_tokens),numeral(x.usage_unknown)]
  ]:[])
  const reviews=courseLevels.map(([key,label,title,max])=>{
    const items=a.reviews[key]
    if(!items.length)return ''
    return '<h3>'+title+' · '+label+'　'+courseScore(a.scores[key])+' / 100</h3>'+
      items.map(item=>'<details><summary>'+esc(item.label)+'　'+courseScore(item.points)+' / '+max+'</summary>'+
        '<p>'+esc(item.reason)+'</p>'+
        (item.candidate?'<p>复现实现　<code>'+esc(item.candidate)+'</code></p>':'')+
        (item.reference?'<p>作者实现　<code>'+esc(item.reference)+'</code></p>':'')+'</details>').join('')
  }).join('')
  return '<details class="q-more q-course-review"><summary>'+courseName(a,i)+'　'+esc(a.execution.scope)+'　查看评分依据与代码行</summary>'+
    '<p>尝试编号　<code>'+esc(a.id)+'</code></p>'+
    (usage.length?table(['调用','次数','失败','已知输入 Token','已知输出 Token','用量未知（次）'],usage)+
      note('外评请求失败只计入外评账本。未返回货币账单，金额未知。'):'')+
    (reviews||note('没有可用的逐项评分依据。'))+'</details>'
}

function coursePanel(d){
  if(!d)return ''
  if(d.unavailable)return panel('课程复现评价','归档演练',note('课程记录暂时无法核对。其余实验仍可查看。'))
  const overall=d.overall
  const entries=d.attempts.map((a,i)=>{
    const e=a.execution
    const value=e.metric==='MSE'?'MSE '+n(e.value,6):'Top-1 '+pct(e.value)
    const ref=e.metric==='MSE'?n(a.reference,4):pct(a.reference)
    return [courseName(a,i),'<strong>'+courseScore(a.scores.mixed)+'</strong>',
      courseScore(a.scores.paper),courseScore(a.scores.code),
      e.success?'成功':'<b class="q-course-alert">失败</b>',n(e.elapsed_seconds,1),value,ref,pct(a.gap_percent)]
  })
  const failures=d.attempts.map((a,i)=>a.execution.success?'':note('<b class="q-course-alert">'+courseName(a,i)+
    ' 执行失败</b>　'+(a.execution.reasons.map(esc).join('。')||'缺少失败原因。'))).join('')
  const budget=Number.isFinite(d.budget_seconds)?numeral(d.budget_seconds)+' 秒':'未指定'
  const rate=Number.isFinite(overall.success_rate)?pct(overall.success_rate*100):'—'
  return panel('课程复现评价','<b class="q-course-alert">CPU 限定规模 · 归档演练 · 非官方榜单</b>',
    stats([['综合对齐 · Mixed-Level',n(overall.mixed,2)+' / 100','论文 '+n(overall.paper,2)+' 分 · 代码 '+n(overall.code,2)+' 分'],
           ['执行成功率',rate,'共 '+d.attempts.length+' 次尝试 · 按论文等权'],
           ['平均性能差距',pct(overall.gap_percent),'差距越小越好 · 失败计 100%']])+
    '<p class="q-foot q-course-budget"><b class="q-course-alert">事后设定的单次预算为 '+budget+'</b>。从请求 CPU 训练计至独立复算完成，包含暂停与重试。</p>'+
    table(['尝试','综合','论文','代码','执行','用时（秒）','测试指标','参考值','性能差距'],entries)+failures+
    note('Mixed-Level 将复现代码与论文关键点、作者实现共同对照。Paper-Level 和 Code-Level 分别以论文关键点和作者实现为依据。评审模型为 '+esc(d.model||'未记录')+'。')+
    note('成功时，性能差距为实测值与参考值之差的绝对值除以实测值。先对每篇的尝试取平均，再按论文等权汇总。缺失值显示为“—”。')+
    d.attempts.map(courseReview).join(''))
}

function agent(d,course){
  const cuts=d.rows.find(x=>x.kind==='cut'),healthy=d.rows.find(x=>x.kind==='control')
  const ready=d.reviewed===d.samples
  const stress=d.stress
  const rows=d.rows.map(r=>{
    const quality=['control','permutation'].includes(r.kind)
    const passed=r.second.pass
    return [labels[r.kind],r.total,r.old.pass,r.first.pass,
      r.reviewed?`<strong>${passed}</strong>`:'—',
      r.reviewed?r.second.hold:'—',quality?'—':ratio(r.repaired,r.reviewed)]
  })
  const changes=stress.map((r,i)=>[i?'局部重连':'历史部件替换',ratio(r.total,40),ratio(r.passed,r.within),ratio(r.preserved,r.within),r.total===40?ratio(r.excess_hold,8):'—'])
  return coursePanel(course)+section('验证器能拦住哪些错误？','用同一份实现比较原流程、加入梯度检查后的流程，以及允许局部重连的流程。只有重新通过全部检查才记录为修复成功。',
    stats([['梯度错例的初次放行',cuts.old.pass+' → '+cuts.first.pass,'共 '+cuts.total+' 个断路，越少越好'],
           ['正确实现通过',ratio(healthy.first.pass,healthy.total),'含等价实现与冻结分支'],
           ['只重连梯度后通过',ratio(cuts.local,cuts.reviewed),ready?'全部复测完成':'按已完成断路样本计算']])+
    panel('逐组核对初次决策','新版已复测 '+ratio(d.reviewed,d.samples),
       table(['样本','总数','原放行','加梯度后放行','新版放行','新版待核','新版修复通过'],rows)+
       note('错例放行表示漏检。正确对照放行表示通过。交换投影在同步交换参数时等价，直接复用旧权重会改变输出，单列观察。'+(ready?'':'新版部分行仍在运行。')))+
    panel('修复能保留原写法吗？','组合压力测试',
       table(['修复方式','完成数','预算内复测通过','保留正确改写','超限暂停'],changes)+
       note('两组使用相同的 40 个输入。每组包含 8 个正常样本、24 个预算内错误和 8 个超限场景。保留正确改写要求通过复测，且计算图与同组正确版本逐项一致。'))+
    note('这组实验衡量已有两篇论文中的受控错误。相同样本的重复执行不增加样本量，结果不能直接推算新论文上的错误率。'))
}

function curvePlot(row){
  const all=[...row.raw,...row.ema]
  if(!all.length)return note('第 1 轮结束后显示验证曲线。')
  const min=Math.floor((Math.min(...all)-0.005)*100)/100,max=Math.ceil((Math.max(...all)+0.005)*100)/100
  const x=i=>58+i*644/9, y=v=>152-(v-min)/(max-min)*132
  const plot=(values,cls)=>`<g class="${cls}"><polyline points="${values.map((v,i)=>x(i)+','+y(v)).join(' ')}"/>${values.map((v,i)=>`<circle cx="${x(i)}" cy="${y(v)}" r="3.5"><title>第 ${i+1} 轮 · ${n(v,7)}</title></circle>`).join('')}</g>`
  const description=['普通参数 '+row.raw.map(v=>n(v,6)).join('，'),'指数平均 '+row.ema.map(v=>n(v,6)).join('，')].join('。')
  return `<div class="q-legend"><span>普通参数</span><span>指数平均参数</span></div><svg class="q-chart" role="img" aria-label="${description}" viewBox="0 0 735 186">${[max,(min+max)/2,min].map(v=>`<text x="43" y="${y(v)+4}" text-anchor="end">${n(v,3)}</text><line x1="58" x2="702" y1="${y(v)}" y2="${y(v)}"/>`).join('')}${Array.from({length:10},(_,i)=>`<text x="${x(i)}" y="177" text-anchor="middle">${i+1}</text>`).join('')}${plot(row.raw,'q-raw')}${plot(row.ema,'q-ema')}</svg>`
}

function equalDirections(data){
  if(!data?.length)return ''
  const names={single:'新测 · 单处',double:'新测 · 双处',all:'新测合计'}
  const rows=data.flatMap(z=>z.rows.map(x=>[z.historical?'历史回归':names[x.key],x.n,x.F.correct,x.R.correct,x.G.correct,
    x.G.partial,x.G.wrong,x.G.inconclusive,x.G.passed,numeral(x.G.extra)]))
  return panel('多测几次，还是选好方向？','同一输入 · 两组增加相同次数的测量',
    table(['样本','故障数','原定位','随机定位','引导定位','部分定位','错报位置','待核','漏过','每组附加方向'],rows)+
    note('只复查已有线索但未定位的情况。随机组和梯度引导组每个输入各测三个方向。前三项定位数只计找全且没有多报的故障。部分定位、错报位置、待核和漏过均为引导组的结果。')+
    data.map(z=>note((z.historical?'历史回归':'新增条件')+'的正常对照通过数，原方法 '+ratio(z.normal.F,z.controls)+'，随机组 '+ratio(z.normal.R,z.controls)+'，引导组 '+ratio(z.normal.G,z.controls)+'。')).join(''))
}

function deepResults(data,name){
  const s=data?.['sweep-fresh']
  if(!s)return ''
  const old=data['sweep-archive']
  const z=data['zero-fresh']
  const recorded=data['zero-archive']
  const entry=(r,who)=>[who,r.after.n,r.before.correct,r.after.correct,r.after.failed,r.after.inconclusive,
    r.after.passed,ratio(r.clean.passed,r.clean.n)]
  const rows=s.rows.map(v=>entry(v,name[v.model]))
  rows.push(entry(s,'新测合计'))
  const sweep=stats([['逐张量检查前',ratio(s.before.correct,s.before.n),'完整定位 · 故障条件'],
    ['逐张量检查后',ratio(s.after.correct,s.after.n),'完整定位 · 同一批故障'],
    ['正确实现通过',ratio(s.clean.passed,s.clean.n),'同一批正常对照']])+
    panel('整组检查通过，局部也正确吗？','逐张量检查 · 93 个新增条件',
      table(['模型','故障数','原定位','新定位','明确检出','待核','漏过','正常通过'],rows)+
      note('没有定位就逐个张量测量，包括整组通过的实现。明确检出只需确认异常，完整定位还要恰好找到全部故障张量。新增 '+numeral(s.probes)+' 个方向、'+numeral(s.forwards)+' 次前向计算。')+
      (old?note('另看上一轮 '+old.after.n+' 个已知故障，漏过 '+old.before.passed+' → '+old.after.passed+'，完整定位 '+old.before.correct+' → '+old.after.correct+'。这批记录不加入上表。'):''))
  if(!z||!recorded)return sweep
  function row(k,title){
    return [title,k.after.n,k.before.correct,k.after.correct,k.after.inconclusive,k.after.passed,ratio(k.clean.passed,k.clean.n)]
  }
  return sweep+panel('一个坐标的梯度突然变成零，怎么查？','仅沿零坐标的方向再测',
    table(['条件','故障数','原定位','补查后定位','待核','漏过','正常通过'],
      [row(z,'新测 · 单处清零'),row(recorded,'上表回归 · 多类故障')])+
    note('只扰动自动微分报告为零的坐标，检查前向结果是否随之变化。第一行是新测样本，第二行复用上表的 93 个条件。')+
    note('另构造 '+z.cancel.n+' 个真实导数为零的对照，'+(z.cancel.n-z.cancel.inactive)+' 个达到精确零，'+z.cancel.inactive+' 个有舍入残差。合计 '+z.cancel.failed+' 次明确警报。梯度减半但仍非零时，单靠本项只发现 '+ratio(z.half.failed,z.half.n)+'。没有警报不能作为通过依据。'))
}

function precisionStudy(s,name){
  if(!s)return ''
  const p=s.total,m=s.midpoint
  const types={half:'反向导数减半',stop:'显式截断后减半',small:'缩小 1%'}
  const rows=Object.entries(s.actions).map(([k,v])=>[types[k],v.n,v.old,v.old_hold,v.new,v.exact,v.pending])
  const summary=stats([['复查前定位',ratio(p.old,p.n),'另有 '+p.old_hold+' 个待核 · '+p.old_pass+' 个误放'],
    ['复查后定位',ratio(p.new,p.n),'其中 '+p.exact+' 个找到张量内坐标'],['正常对照通过',ratio(s.clean,32),'含真实斜率变化']])
  const report=panel('梯度仍然存在，能发现它只偏了 1% 吗？','16 个位置 · 80 个受控条件',
    table(['错误写法','故障','原定位','原待核','新定位','精确到坐标','仍待核'],rows)+
    note('重放前向计算找出可疑位置，再回到原程序，改变该位置的输入，用两种步长、两个输入核对斜率。新增定位来自原来待核的条件。不能用这个差值推算错误放行率。')+
    note(Object.entries(s.rows).map(([k,v])=>name[k]+'　'+v.old+' → '+v.new+' / '+v.n).join('　·　')))
  if(!m)return summary+report
  const a=m.total
  return summary+report+panel('只有一个步长能测准时，补测相邻步长有用吗？','另一批 24 个位置 · 96 个条件',
    table(['模型','有效故障','原定位','补测后','仍待核','未生效'],Object.entries(m.rows).map(([k,r])=>
      [name[k],r.n,r.old,r.new,r.pending,r.inactive]))+
    note('精确到坐标的次数从 '+a.old+' 增至 '+a.new+'，共补测 '+a.calls+' 次。多找到的三个错误都在同一个 SimVP 位置。其余 '+a.inactive+' 次干预时原导数恰为零，不计成检出或漏报。正常对照 '+ratio(m.clean,24)+' 无警报。')+
    note('两批实验都在已研究的四种接口中改变局部导数。诊断不改源码，也不能单独批准训练。'))
}

function siteStudy(d,cases,name){
  if(!d)return ''
  const rows=d.rows.map(r=>[cases[r.task],r.tensors,numeral(r.coordinates),
    r.lines.length?'第 '+r.lines.join('、')+' 行':'无梯度警报',r.after?'无梯度警报':'待核'])
  const h=d.internal
  const inner=h?h.rows.map(r=>[name[r.name],ratio(r.old,r.targets),ratio(r.new,r.targets),ratio(r.quiet,r.n-r.targets),r.wrong,r.held]):[]
  return panel('能从异常梯度找到对应的源码行吗？','四条实际任务 · 同一份代码测两次输入',
    table(['修复前任务','影响张量','影响坐标','共同指向','修复后'],rows)+
    note('表中是每次输入的影响量。仅在内存中逐项恢复梯度，检查前向值是否保持不变、导数能否与重放及数值测量吻合。注意力轴写错时，导数仍可自洽，须另外核对论文公式。')+
    note('输出层对照中，只查单处能找全 '+ratio(d.single,d.target)+'，检查组合后找全 '+ratio(d.exact,d.target)+'。另有 '+d.quiet+' 组正常、'+d.held+' 组位置有歧义或不适用，后者保留待核。'))+
    (h?panel('把断点移到模型内部','四个接口 · 每组含前段、后段与两处同时断开',
      table(['重放图','原定位','补测后','对照无警报','误指','待核'],inner)+
      note('三个条件都定位正确的有 '+h.pairs+' 组。这些行位于实验生成的程序，原步骤已经找全，不需要补测。')+
      note('另查历史样本。SimVP 补测 '+h.extra+' 次后，两种输入共同指向第 125 行，定位由 '+ratio(h.old,h.past)+' 变为 '+ratio(h.new,h.past)+'。该例已用于开发，不能据此估计未见论文的收益。所有定位供复查，训练许可不变。')):'')
}

function unitStudy(d){
  if(!d)return ''
  const desc={native:'原始输出',small:'只换单位',offset:'缩小后另加偏移'}
  const cells=(name,item)=>[name,...['R','RU','D','DU'].map(k=>ratio(item[k],24))]
  const rows=d.views.map(v=>cells(desc[v.key],v.hits))
  rows.push(cells('三种都找到',d.all))
  const x=d.pairs.DU
  return panel('同样的错误，换个单位还找得到吗？','24 个位置 · 每处两组输入 · 单点复核前',
    table(['定位成功','再随机','随机加换算','定向','定向加换算'],rows)+
    note('换算只重用两次输入的实测值。定向加换算后，原始输出与只换单位的条件中，有 '+x.both+' 个位置都找到，仅原始找到 '+x.native_only+' 个，仅换单位找到 '+x.small_only+' 个。')+
    note('另测正常条件和尖点各 72 个，定向加换算分别误报 '+d.normal.DU+' 和 '+d.corners.DU+' 个。三行受控错误共用同一批位置。换算只补充线索，不改变训练许可。'))
}

function shapeStudy(d){
  if(!d)return ''
  const g=d.groups
  const rows=[
    ['原有平滑故障','history/fault'],['原有折点误报','history/corner'],['原有正常误报','history/clean'],
    ['新增平滑故障','new/smooth'],['新增较大折点误报','new/medium'],['新增较小折点误报','new/tiny'],['新增正常误报','new/clean']
  ].map(([label,key])=>[label,...['S','C','M'].map(k=>ratio(g[key][k],g[key].n))])
  const chosen=d.adopted?'七档':'固定两档'
  return panel('哪些线索经得起更小步长的复查？','原有 24 个位置 · 另加 56 个解析对照',
    table(['复查的条件','单点线索','两档复核','七档复核'],rows)+
    note('平滑故障要尽量找全，折点和正常输入的误报要尽量少。原有条件沿用上表的三个输出版本，每一行的 72 次测量来自相同的 24 个位置。')+
    note('沿着同一坐标缩小扰动。平滑曲线两侧的斜率差会缩小，绝对值在折点的差会留下。只读诊断采用'+chosen+'复核，无法确认时保留待核。'))
}

function directionStudy(d,names){
  if(!d)return ''
  const fixed=d.strict
  const rows=d.tasks.map(x=>[names[x.key],...['B','R','D'].map(k=>ratio(x.hits[k],x.total))])
  rows.push(['三个尺度都找到',...['B','R','D'].map(k=>ratio(fixed[k],16))])
  return panel('换一个观察方向，能查出更多反传问题吗？','四个向量接口 · 相同输入、权重与判错规则',
    table(['完整定位','初检','再随机一次','按输出变化定向'],rows)+
    note('每个接口 4 个位置，每处测试 3 个信号尺度。两次输入都确认同一位置才计入。相对再随机一次，定向复查多找到 '+d.gain+' 个、失去 '+d.loss+' 个。')+
    note('另测 48 个正常条件和 48 个尖点。定向组误报分别为 '+d.clean.wrong+' 和 '+d.corners.wrong+' 个，尖点待核 '+d.corners.inconclusive+' 个。只能在诊断向量输出时换方向，训练目标和许可保持不变。'))
}

function incrementStudy(d){
  if(!d)return ''
  const names={conv:'一维卷积',attention:'自注意力',network:'合计'}
  const s=d.networks.at(-1),weak=d.scales.at(-1)
  return panel('很小的分支梯度，能从总损失里找回来吗？','两个小网络 · 共 8 个位置',
    table(['网络','分项复查前','分项复查后','仍待核'],d.networks.map(x=>
      [names[x.name],ratio(x.old,x.n),ratio(x.now,x.n),x.pending]))+
    note('先测相关分支的变化，再按符号合并。两种错误写法都找全的位置与系数组合，从 '+ratio(d.grouped[0],24)+' 增至 '+ratio(d.grouped[1],24)+'。全部 '+s.pending+' 个待核条件都在最小系数 10⁻⁷ 下，该组找全 '+ratio(weak.now,weak.n)+'。')+
    note('24 个正常对照没有新警报，24 个尖点都保留待核。可用 <code>diagnose 任务名 --increments</code> 只读复查。4 条实际任务的 8 份实现都没有需要追加测量的匹配位置。'))
}

function locationStudy(d){
  if(!d)return ''
  const title={sparse:'已知 · 两处失配',recurrent:'新 GRU 与 LSTM',known:'已知 · 二次函数',stress:'新三次与正弦函数'}
  const s=d.groups
  return panel('同一张量的两处错误，能同时找全吗？','定位到坐标 · 两次不同输入',
    table(['测量对象','补查前找全','补查后找全','仍待核','额外求值'],Object.entries(s).map(([k,v])=>
      [title[k],ratio(v.before,v.n),ratio(v.after,v.n),v.held,numeral(v.calls)]))+
    note('分别从左、右两侧估算斜率，消除平滑曲线弯曲造成的一部分偏差。已知样本中，补上的两次来自同一个 GRU 位置的两种写法。新网络原本就能找全，新增收益出现在解析函数上。')+
    note('新网络正常对照 '+ratio(d.clean,12)+' 无警报。新函数正常对照 '+ratio(d.normal,24)+' 无警报，尖点 '+ratio(d.kinks,24)+' 保留待核。候选超过四处时，'+ratio(d.overflow,20)+' 未宣称完整定位。'))
}

function examplePanel(records,cases){
  if(!records?.length)return ''
  const show=list=>{
    const terms=new Map()
    for(const {name,flat_index} of list){
      if(!terms.has(name))terms.set(name,[])
      terms.get(name).push(flat_index)
    }
    return [...terms.entries()].map(([name,ids])=>name+'　'+ids.sort((a,b)=>a-b).join('、')).join('<br>')||'未见梯度警报'
  }
  return panel('真实任务上，哪些位置经得起交叉复查？','历史版本 · 只读',
    table(['复现任务','初稿确认的部分位置','修复后'],records.map(r=>[cases[r.task],...r.cases.map(show)]))+
    note('每个数字是张量内从 0 开始的扁平位置，两次输入都测到了失配。三份初稿超出完整定位范围，仅列出部分例子。上游参数可能受下游断路影响，不能据此认定出错的代码行。')+
    note('注意力轴写错时，前向和反向仍可能自洽。该任务靠独立公式检查发现，梯度诊断不改变训练许可。'))
}

function transfers(d){
  if(!d?.trials?.length)return section('不同模型能共用一种诊断方法吗？','未找到已复核的数值记录。','')
  const name={itransformer:'iTransformer',dkd:'DKD',simvp:'SimVP',tdgnn:'TDGNN-w',all:'合计'}
  const cases={'traffic-reconnect':'Traffic · 查询断路','dkd-reconnect':'DKD · 损失断路','traffic-repair':'Traffic · 注意力轴','dkd-recovery':'DKD · 早期复现'}
  const status={passed:'一致',failed:'失配',inconclusive:'待核',repair:'要求修复',pass:'放行',hold:'待核'}
  const kind={one:'单一故障',two:'双故障',control:'正常对照'}
  const results=d.trials.map(x=>[kind[x.kind],x.B.n,x.B.failed,x.C.failed,x.kind==='control'?'—':x.B.exact,x.kind==='control'?'—':x.C.exact,x.C.inconclusive])
  const rows=d.balanced.map(x=>[name[x.key],x.C.n,x.C.exact,x.D.exact,x.D.inconclusive,x.D.passed,ratio(x.controls.D.passed,x.controls.D.n)])
  const extra=d.isolation||[]
  const weak=(d.weak||[]).map(x=>[name[x.key],x.E.n,x.E.failed,x.E.exact,x.F.failed,x.F.exact,
    x.triggered,x.extra,ratio(x.clean.F.passed,x.clean.F.n)])
  const separated=extra.map(x=>[x.fresh?'新条件':'历史回归',x.E.n,x.C.exact,x.D.exact,x.E.exact,x.E.failed,x.E.inconclusive,x.E.passed,ratio(x.clean.passed,x.clean.n)])
  const live=d.live.map(r=>[cases[r.task],status[r.steps[0].status],status[r.steps[0].gate],status[r.steps[1].status],status[r.steps[1].gate]])
  const alarm={quiet:'无新警报',failed:'确认失配',inconclusive:'待核'}
  const located=(d.locations||[]).map(({task,points:[v0,v1]})=>
    [cases[task],v0.leads??'已定位',v0.before,alarm[v0.alarm],v0.after,alarm[v1.alarm]])
  const a=d.trials[1].C,b=d.trials[2].C,c=d.trials[0].C
  const newest=unitStudy(d.units)+shapeStudy(d.shape)+directionStudy(d.directions,name)+siteStudy(d.sites,cases,name)+incrementStudy(d.increments)+precisionStudy(d.precision,name)+locationStudy(d.positions)+examplePanel(d.examples,cases)+deepResults(d.coverage,name)
  return section('反向传播错了，能找到具体位置吗？','对四个模型接口分别改变梯度，保持前向结果不变。系统需要在两组输入中找全被改动的张量，不能多报。历史回归和新条件分开计数。',
    newest+(newest?'<details class="q-more"><summary>查看早期对照与复查方法</summary>':'')+
    stats([['多方向完整定位',ratio(a.exact+b.exact,a.n+b.n),'第一组 · 单故障和双故障'],['双故障全部找全',ratio(b.exact,b.n),'第一组 · 同时定位两处'],['正常对照通过',ratio(c.passed,c.n),'第一组 · 恒等变换']])+
    panel('多方向能找出两处故障吗？','第一组 · 114 个条件',table(['条件','数量','单方向检出','多方向检出','单方向定位','多方向定位','多方向待核'],results)+
      note('原方法至多返回一个位置。多方向检查允许沿两侧继续查找。发现异常但没有找全位置，不计入完整定位。'))+
    (rows.length?panel('平衡各组参数的影响','第二组 · 108 个新条件',
      table(['模型','故障数','原定位','平衡后定位','待核','错误放行','正常通过'],rows)+
      note('和多方向检查相比，仅改变选取扰动向量的方法。新条件包含局部清零和元素错位。之前用于开发的 3 个待核案例不计入此处。')):'')+
    (extra.length?panel('逐个复查可疑张量，能多找回多少？','沿用第二组作回归 · 新条件另计',
      table(['样本','故障数','多方向定位','平衡定位','复查定位','检出','待核','放行','正常通过'],separated)+
      extra.map(x=>note((x.fresh?'新条件':'历史回归')+'相对平衡方法，完整定位新增 '+x.gain+' 个，丢失 '+x.loss+' 个。额外测量 '+numeral(x.extra)+' 个方向。')).join('')+
      note('复查时单独扰动可疑位置，再检查剩余张量。检出包含确认有异常但未找全位置的条件。最后四列均为复查后的结果。')):'')+
    (weak.length?panel('只改一个坐标，整组检查能看出来吗？','新测 64 个微小故障和 32 个正常对照',
      table(['模型','故障数','原检出','原定位','补查后检出','补查后定位','补查数','附加方向','正常通过'],weak)+
      note('把一个张量的梯度缩小，或屏蔽一部分坐标。只有整组结果待核且留下定位线索时才追加测量。定位指找全对应张量，不要求指出具体元素。DKD 有一处已检出，但两个输入的局部证据不足，未计为定位成功。')):'')+
    equalDirections(d.alignment)+(newest?'</details>':'')+
    panel('回到实际任务核对','四条已有记录',table(['原任务','修复前梯度','原流程','修复后梯度','复测流程'],live)+
      note('注意力轴用错时，梯度仍然与前向一致。独立的公式检查发现了这类错误。两条 DKD 记录分别检查目标和非目标类别的损失。'))+
    (located.length?panel('能把排查范围缩小到哪些参数？','原任务的只读复查',
      table(['任务','原可疑张量','原定位数','零坐标复查','合并后定位数','修复后复查'],located)+
      note('Traffic 查询分支断开时，两个输入都把范围缩小到两个注意力层的投影权重和偏置。多个参数受同一处断路影响。DKD 的非目标损失断开时仍有其他梯度，须保留原诊断。')+
      note('命令行可执行 <code>python -m paperflow diagnose 任务名 --zeros</code>。本项不签发训练许可。')):'')+
    note('在已研究论文中人为改变实现，只能测出这些条件下的表现。尚无法由此估计全新论文的错误率。'))
}

function comparePooling(s){
  if(!s.pooling)return ''
  const group=s.split==='confirm'?'内部确认':'公开开发集'
  const names={D:'学习段落权重',U:'全文等权平均',S:'只读本段向量',L:'线性校正'}
  const {any_of:h,sets:c}=s.pooling
  const lines=['D','U','S','L'].map(k=>[names[k],ratio(h.hits[k],s.any_of.n),ratio(c.hits[k],s.sets.n)])
  const u=h.comparisons.U,v=c.comparisons.U
  const describe=(a)=>'新增 '+a.gain+' 题，丢失 '+a.loss+' 题，净变化 '+n(a.delta,2)+' 个百分点'
  return panel('学到的段落权重有多少帮助？',group+' · 同一组问题',
    table(['段落聚合方式','任一命中','完整覆盖'],lines)+
    note('与等权平均相比，学习权重后任一命中'+describe(u)+'。完整覆盖'+describe(v)+'。')+
    note('任一命中差值按论文重采样的 95% 区间为 '+u.bounds.map(x=>n(x,2)).join(' 至 ')+' 个百分点。前三种方案的初始参数、批次顺序和训练轮数相同。所有方案都能看到段落排名与相邻段落得分。'))
}

function sections(d){
  if(!d)return ''
  const names={W:'关键词去重',G:'学习后去重',H:'分章学习排序',I:'分章关键词',J:'分章等距浏览',K:'全文首段加分章'}
  const lines=Object.entries(names).map(([key,title])=>[title,...['forecast','dkd','simvp','tdgnn'].map(p=>d.rows[p][key]),ratio(d.totals[key],20)])
  return panel('什么时候值得按章节查找？','每篇同样展示 15 段',
    table(['方式','iTransformer','DKD','SimVP','TDGNN-w','总计'],lines)+
    note('每篇用 5 条已存短语核对。分章查找优先读方法和实验。等距浏览只按位置取段落，不使用相关性分数。')+
    note('普通问答中，全文学习排序命中 '+ratio(d.hits.D,d.n)+'。优先指定章节后为 '+ratio(d.hits.H,d.n)+'，保留首段再分章为 '+ratio(d.hits.K,d.n)+'。工作台保留全文查找，分章作为补充。'))
}

function methodReading(d){
  if(!d)return ''
  const names={J:'分章等距',O:'减少重叠',P:'再看技术细节',M:'方法优先'}
  const books={forecast:'iTransformer',dkd:'DKD',simvp:'SimVP',tdgnn:'TDGNN-w'}
  const rows=d.totals.map(x=>[names[x.key],numeral(x.words),x.methods,x.experiments,ratio(x.reference,20),ratio(x.additional,5),ratio(x.p0,10)])
  return panel('怎样多读方法，又不增加取段词数？','四篇课程论文 · 每篇 15 段',
    table(['初读目录','展示词数','方法段','实验段','参考短语','另取窗口','P0 规格'],rows)+
    note('方法优先多找到 DKD 和 SimVP 的四条参考，但也丢了两条补充依据。P0 规格总数不变，具体进出各两条。任务中的“初读论文”默认分章等距，切换“方法优先”可找标有“新增”的位置。')+
    '<details class="q-more"><summary>按论文查看新增段落和短语覆盖</summary>'+
    table(['论文','每篇词数','新增段落','分章等距','方法优先'],d.papers.map(x=>
      [books[x.key],numeral(x.words),x.added,ratio(x.before,5),ratio(x.after,5)]))+
    note('两个目录各自满足相同的词数上限。合并阅读会增加总词数。短语命中只用于检查原文位置。')+'</details>')
}

function initialReading(d){
  if(!d)return ''
  const names={U:'全文等距',R:'全文择段',C:'限制总词数',J:'分章等距',B:'分章择段',T:'公式与细节'}
  const [check,dev]=d.reports
  const r=d.course
  const show=(x,k)=>ratio(x.hits[k],x.n)
  const rows=Object.keys(names).map(k=>[names[k],show(check.sets,k),show(dev.any_of,k),show(dev.sets,k),numeral(dev.costs[k].words),show(r.reference,k),show(r.additional,k),show(r.p0,k)])
  const effect=dev.sets.effects.CU
  return panel('没有具体问题时，先读哪 15 段？','每篇只选一次 · 下表与每题前三段分开计分',
    table(['初读方式','确认完整','开发任一','开发完整','开发总词数','课程短语','其他窗口','P0 规格'],rows)+
    note('在公开开发集，限制总词数相对全文等距多找齐 '+effect.gain+' 题、丢失 '+effect.loss+' 题。净增 '+n(effect.delta,2)+' 个百分点，按论文重采样的中间 95% 为 '+effect.bounds.map(x=>n(x,2)).join(' 至 ')+'。每篇单独限制词数，可能未用完 15 段。')+
    note('在课程论文中，全文择段选出的 60 段中有 '+d.distribution.e+' 段在实验部分，只有 '+d.distribution.m+' 段来自方法部分。工作台的“初读论文”保留分章等距。P0 规格含重合标注，单独展示。'))
}

function sectionBias(d){
  if(!d)return ''
  const title=r=>(r.split==='dev'?'开发':'确认')+' · '+(r.metric==='any_of'?'任一':'完整')
  const docs=d.rows.map(r=>[title(r),r.n,...['D','H','G','E'].map(k=>r.hits[k]),r.gain+' / '+r.lost,n(r.change,2)+' ['+r.bounds.map(x=>n(x,2)).join(', ')+']'])
  const course=d.course.map(r=>[r.group==='reference'?'课程原文':'另取窗口',r.n,...['D','H','G','E'].map(k=>r.hits[k]),'—','—'])
  return panel('只微调章节得分，有没有改善？','保持原有全文候选 · 各次先拟合后计分',
    table(['证据','总数','全文','整章提前','统一偏移','按题型偏移','新增 / 丢失','差值与区间，百分点'],docs.concat(course))+
    note('最后两列比较按题型偏移与全文。区间按论文配对重采样。开发集多找齐了几套证据，至少命中一处的题数和课程原文覆盖却下降，保留原全文排序。')+
    note('课程论文每篇展示 15 个不重复的窗口，合并五问检查原文短语。另取窗口出自同四篇论文。'))
}

function retrieval(d){
  if(!d)return ''
  const dev=d.scores.find(x=>x.split==='dev')
  const labels={A:'关键词',B:'前 12 段重排',C:'全文重排',D:'学习排序',D12:'学习排序 · 限 12',E:'名次融合',F:'融合后去重',G:'学习后去重'}
  const show=(row,key)=>row?ratio(row[key].hits.D,row[key].n):'待评测'
  const title=d.choice?(d.choice.architecture==='linear'?'线性校正':'跨段落注意力'):'待选型'
  const blocks=d.scores.map(s=>{
    const hits=s.any_of,complete=s.sets
    const lines=['A','B','C','D','D12'].map(k=>[labels[k],ratio(hits.hits[k],hits.n),pct(hits.hits[k]*100/hits.n),ratio(complete.hits[k],complete.n),pct(complete.hits[k]*100/complete.n)])
    return panel(s.split==='dev'?'公开开发集':'训练集内的独立确认',s.papers+' 篇论文',
      table(['检索方式','任一命中','命中率','完整覆盖','覆盖率'],lines)+
      note('从前 12 段重排扩展到全文，命中数变化 '+(hits.hits.C-hits.hits.B)+' 题。相同全文候选下，学习排序再变化 '+(hits.hits.D-hits.hits.C)+' 题。'))
  }).join('')
  const extra=d.coverage?panel('换成课程里的四篇论文','20 条已知原文短语',
    '<div class="q-compare">'+Object.entries(d.coverage).map(([k,v])=>
      '<div class="q-score '+(k==='D'?'q-emphasis':'')+'"><span>'+labels[k]+'</span><div><i style="width:'+v*5+'%"></i></div><strong>'+ratio(v,20)+'</strong></div>').join('')+'</div>'+
    note('每篇提五个固定问题，每问展示三段。去重会把重复位置分给其他候选。命中以指定页中的完整短语为准，其他位置也可能有充分依据。')):''
  return section('能在前三段中找到论文证据吗？','对同一篇英文论文中的候选段落排序。任一命中要求展示的三段中至少出现一处标注，完整覆盖要求找齐至少一套可定位证据。',
    stats([['本机拟合',title,d.choice?'固定训练 '+d.choice.epoch+' 轮 · 3 个种子':'按论文划分选型'],['任一命中',show(dev,'any_of'),'公开开发集 · 学习排序'],['完整覆盖',show(dev,'sets'),'公开开发集 · 学习排序']])+
    (!dev?panel('本地编码进度','问题与段落配对',finish(d.pairs,184122)+note(numeral(d.pairs)+' / 184,122 对。先在训练集内完成选型与确认，再评估公开开发集。')):'')+
    initialReading(d.initial)+methodReading(d.focus)+blocks+d.scores.map(comparePooling).join('')+extra+sections(d.sections)+sectionBias(d.bias)+note('QASPER 开发集曾用于早期评估。这里衡量证据定位，无法直接推出问答准确率或论文复现成功率。点击任务中的“核对上下文”可回到原文。'))
}

function readoutPanels(report){
  if(!report?.fits?.length)return ''
  const rows=report.fits.map(x=>[x.seed,x.strength,n(x.before,7),n(x.after,7),n(x.before-x.after,7)])
  const tests=report.tests.map(x=>[x.tag==='confirmation'?'确认种子均值':x.tag,n(x.before,7),n(x.after,7),n(x.before-x.after,7),x.bounds.map(t=>n(t,6)).join(' 至 ')])
  return panel('固定编码器，单独重估输出层','补充实验 · 训练段 3,023 个起点',
    table(['种子','正则强度','原验证 MSE','调整后验证 MSE','降低量'],rows)+
    note('固定已训练的特征，对 862 个变量重新拟合最后的线性映射。正则强度仅由开发种子 2026 在验证集上选择。')+
    (tests.length?table(['测试种子','原测试 MSE','调整后测试 MSE','降低量','重采样中间 95%'],tests)+
      note('正值表示降低误差。确认组有 '+numeral(report.tests.at(-1).origins[0])+' 个起点改善，'+numeral(report.tests.at(-1).origins[2])+' 个起点变差。对照不叠加预测取平均或残差校准。'):note('等待独立测试。')))
}

function singlePanel(d){
  if(!d)return ''
  const label=d.refit!=null?'已复算原预测和输出层修正':d.mse!=null?'已复算原预测':'最后保存的进度'
  const proof=d.same===true?'测试预测文件与开发种子逐字节一致。':d.same===false?'预测与开发种子的记录有差别，请检查运行条件。':''
  return panel(d.repaired?'从自动修复后的任务重新训练':'从已核验的任务重新训练','同一种子 2026 · '+label,
    finish(d.epochs,10)+
    table(['完整轮次','当前最低验证 MSE','独立测试 MSE','再拟合输出层后'],
      [[ratio(d.epochs,10),n(d.val,7),n(d.mse,7),n(d.refit,7)]])+
    note('重新核验训练许可，宽度 256，前 6 轮学习率恒定，之后减半。'+proof+'同种子重放用于查验执行过程，不增加独立样本。'))
}

function lastFourPanel(r){
  if(!r)return ''
  const names={width:'宽度 32 到 256',decay:'后四轮减半',averaging:'参数平均'}
  const p=r.pairs.ema
  return panel('扩大模型和降低学习率，各有多少作用？','开发种子 2026 · 仅验证集',
    note('宽度 256 的两组共用第 6 轮断点。四轮中每个训练窗口和批次顺序都已核对。第 10 轮平均参数下，后期减半让验证 MSE '+(p.mean>=0?'降低 ':'升高 ')+n(Math.abs(p.mean),6)+'。')+
    table(['隐藏宽度','恒定 · 普通','恒定 · 平均','减半 · 普通','减半 · 平均'],r.grid.map(([w,...v])=>[w,...v.map(x=>n(x,6))]))+
    '<details class="q-more"><summary>查看 1,661 个验证窗口和六种改动顺序</summary>'+
    table(['恒定换为减半','MSE 降低量','重采样中间 95%','改善窗口','退步窗口'],['ema','raw'].map(k=>{
      const t=r.pairs[k]
      return [k==='ema'?'平均参数':'普通参数',n(t.mean,6),t.bounds.map(x=>n(x,6)).join(' 至 '),numeral(t.gain),numeral(t.loss)]
    }))+note('只看宽度 256。区间按连续 168 个预测起点分块重采样，不代表重复训练的波动。')+
    table(['改动','平均降低量','最小值','最大值'],r.parts.map(x=>[names[x.key],n(x.mean,6),n(x.low,6),n(x.high,6)]))+
    note('逐一改变宽度、学习率和参数平均方式，共有六种顺序。每种顺序的验证 MSE 总降幅均为 '+n(r.total,6)+'。负数表示该步误差升高。未用本表重新选择测试模型。')+'</details>')
}

function traffic(d,chosen){
  const group={'2026':'2026 · 开发','2027':'2027 · 确认','2028':'2028 · 确认',confirmation:'两个确认种子均值','average-selected':'所选三种子取平均的额外收益',ensemble:'两种配置分别取平均',correction:'平均后加校准的额外收益'}
  const sensitivity=(d.pairs||[]).map(x=>[group[x.tag],n(x.delta,6),x.bounds.map(t=>n(t,6)).join(' 至 '),x.origins[0],x.origins[2]])
  const dev=d.curves.filter(x=>x.seed===2026)
  const w=d.winner
  const key=r=>[r.seed,r.width,r.schedule].join('-')
  const current=d.curves.find(x=>key(x)===chosen)||d.curves.find(x=>!x.frozen&&x.raw.length)||dev.find(x=>x.width===w?.width&&x.schedule===w?.schedule)||d.curves.filter(x=>x.raw.length).at(-1)||dev.at(-1)
  const curveLink=r=>`<a href="#research/quality/traffic/${key(r)}" ${r===current?'aria-current="true"':''}>${label(r)}</a>`
  const done=dev.filter(x=>x.frozen).length
  const rows=d.curves.map(r=>[r.seed,curveLink(r),ratio(r.raw.length,10),r.raw.length?n(Math.min(...r.raw)):'—',r.ema.length?n(Math.min(...r.ema)):'—',r.frozen?'已冻结':'记录中'])
  const results=d.results.map(r=>[r.seed+(r.seed===2026?' · 开发':' · 确认'),n(r.baseline,7),n(r.selected,7),pct(100*(1-r.selected/r.baseline)),ratio(r.better,3413)])
  const confirm=d.results.filter(row=>row.seed!==2026)
  if(confirm.length===2){
    const a=(confirm[0].baseline+confirm[1].baseline)/2,b=(confirm[0].selected+confirm[1].selected)/2
    results.push(['确认种子均值',n(a,7),n(b,7),pct(100*(1-b/a)),'—'])
  }
  return section('哪种配置能降低预测误差？','用过去 96 小时预测未来 96 小时。开发阶段只看验证集，选定配置后再用两个新种子做配对确认。MSE 越低越好。',
    stats([['开发配置已冻结',ratio(done,5),'每种配置各训练 10 轮'],['验证选定配置',w?'D'+w.width:'待定',w?(w.mode==='raw'?'普通参数':'指数平均')+' · '+(w.schedule==='late'?'后期减半':'恒定学习率'):'所有配置完成后再选择'],['已核对测试结果',ratio(d.results.length,3),'每组覆盖 3,413 个测试窗口']])+
    singlePanel(d.single)+
    lastFourPanel(d.end)+
    (current?panel('验证 MSE 随轮次变化',current.seed+' · '+label(current),curvePlot(current)):'')+
    panel('验证集比较','点击模型名称切换曲线 · 最低 MSE',rows.length?table(['种子','模型与学习率','轮次','普通参数','指数平均','状态'],rows):note('尚无训练记录。'))+
    panel('独立测试结果','按种子配对',results.length?table(['种子','基线 MSE','所选 MSE','误差降幅','改善窗口'],results)+
      note('确认只用 2027 和 2028，先计算各自的误差，再取平均。AutoReproduce 表 7 的参考 MSE 为 0.4008。本机保留两层、两头和训练变量抽样，配置与论文有区别。'):note('尚无通过核验的配对测试结果。验证集分数不会填入测试栏。'))+
    (d.results.length&&d.results.every(r=>r.bands)?panel('误差出现在多远的预测步？','每 24 步汇总一次',
       table(['种子','比较组','1–24','25–48','49–72','73–96'],d.results.flatMap(r=>['baseline','selected'].map(k=>[r.seed,k==='selected'?'所选':'基线',...r.bands[k].map(x=>n(x))])))):'')+
    (d.ensemble?panel('三次独立训练的预测取平均','补充实验 · 包含开发种子',
       table(['方案','测试 MSE'],[['窄模型平均',n(d.ensemble.scores.baseline,7)],['所选方案平均',n(d.ensemble.scores.selected,7)],['再用验证集校准',n(d.ensemble.scores.corrected,7)]])+
       note('全局修正强度为 '+d.ensemble.scale+'。校准额外使用了验证集标签，单独报告。')):'')+
    (sensitivity.length?panel('改善是否集中在少数时段？','每块连续 168 个预测起点',
        table(['配对比较','MSE 降低量','重采样中间 95%','改善窗口','退步窗口'],sensitivity)+
        note('正值表示误差降低。前四行对照窄模型，后面三行分解预测取平均和校准的作用。按时间块重采样 5,000 次，保留模型和时间顺序，不代表重新训练的波动。')):'')+
    (d.sensors?.length?panel('改善覆盖了多少个传感器？','两组确认种子 · 事后分析',
      table(['误差','宽度 32','宽度 256','两次均改善','两次均变差'],d.sensors.map(x=>
        [x.metric.toUpperCase(),n(x.before,6),n(x.after,6),ratio(x.better,862),ratio(x.worse,862)]))+
      note('MSE 为均方误差，MAE 为平均绝对误差。先按同一传感器配对，再统计 2027、2028 两个种子的变化方向。')):'')+
    readoutPanels(d.readout)+
    note('D 表示隐藏宽度。后期减半从第 7 轮开始。每个窗口保留全部 862 个变量用于验证和测试，按训练集统计量标准化。重叠窗口不视为独立重复实验。'))
}

function continuation(arms){
  if(!arms?.length)return ''
  return panel('两条学习率分支的保存进度','第 21 至 24 轮',
    arms.map(row=>note((row.arm==='flat'?'恒定学习率':'线性降低')+' · '+numeral(row.updates)+' / 3,128 次更新'+(row.frozen?' · 权重已冻结':''))+finish(row.updates,3128)).join('')+
    note('以上是最近一次完整保存的进度。两组都完成训练、核对相同输入并独立测试后才展示对照结果。'))
}

function budgetPanel(report){
  if(!report)return ''
  const s=report.scores
  const variants={flat:'保持恒定',linear:'逐步减小'}
  const labels={
    'flat-A->linear-A':'改学习率 · 原始 A','flat-B->linear-B':'改学习率 · 校准 B','flat-C->linear-C':'改学习率 · 平均 C',
    'warmup-A->flat-A':'原始 A 追加恒定 4 轮','warmup-A->linear-A':'原始 A 追加衰减 4 轮',
    'flat-C->flat-flip':'恒定 C 加翻转','linear-C->linear-flip':'衰减 C 加翻转','flat-flip->linear-flip':'改学习率 · 翻转 C'}
  return panel('只有四轮训练时间，如何安排学习率？','补充实验 · 第 24 轮',
    table(['末段学习率','原始 A','校准 B','平均 C','平均 C 加翻转'],Object.entries(variants).map(([key,label])=>
       [label,...['A','B','C','flip'].map(k=>pct(s[key+'-'+k]))]))+
    note('从完全相同的第 20 轮继续，使用同样的样本顺序与增强。首行比较是主要对照，按同一张图比较线性减小和恒定学习率下的原始学生。')+
    table(['配对的改动','改对','改错','净变化','重采样中间 95%'],report.pairs.map(x=>
        [labels[x.tag],x.gain,x.loss,n(x.delta,2),x.bounds.map(t=>n(t,2)).join(' 至 ')]))+
    note('变化量单位为百分点。两个分支共用同一训练起点。包含自定的学习率和推理步骤，单列在主实验外。'))
}

function horizonPanels(d){
  const rows=d.duration
  const arms=d.extension||[]
  if(!rows?.length){
    if(!arms.length)return ''
    const name={plateau:'共同训练 · 第 25 至 44 轮',flat:'恒定 · 第 45 至 48 轮',linear:'线性降低 · 第 45 至 48 轮'}
    return panel('延长训练后，最后四轮的安排还有影响吗？','第 48 轮补充实验',
      arms.map(r=>note(name[r.arm]+' · '+numeral(r.updates)+' / '+numeral(r.total)+' 次更新'+(r.frozen?' · 已冻结':''))+finish(r.updates,r.total)).join('')+
      note('从第 24 轮恒定学习率的断点继续，共享到第 44 轮。显示最近保存的步数，等待两组测试与逐图配对核验。'))
  }
  const names={A:'原始 A',B:'校准 B',C:'平均 C',flip:'平均 C 加翻转'}
  const band=x=>x.bounds.map(t=>n(t,2)).join(' 至 ')
  const v=rows[0].duration_linear
  return panel('训练时长加倍带来多少变化？','同一张图 · 24 轮与 48 轮',
    table(['学生模型','24 轮恒定','24 轮末段降低','48 轮恒定','48 轮末段降低'],
      rows.map(r=>[names[r.view],...r.top1.map(x=>pct(x))]))+
    note('预定主对照看第一行的两个末段降低组。原始学生多训练 24 轮，改对 '+numeral(v.gain)+' 张，改错 '+numeral(v.loss)+' 张，净变化 '+n(v.delta,2)+' 个百分点。')+
    table(['同样降低学习率','改对','改错','时长效应','重采样中间 95%'],rows.map(r=>{
      const t=r.duration_linear
      return [names[r.view],t.gain,t.loss,n(t.delta,2),band(t)]
    }))+
    note('以下分别计算两个终点最后四轮降低学习率相对恒定的增益，再用 48 轮的增益减去 24 轮的增益。单位为百分点。')+
    table(['末段降低的增益','24 轮','48 轮','增益之差','差值区间'],rows.map(r=>
      [names[r.view],n(r.schedule_24.delta,2),n(r.schedule_48.delta,2),n(r.interaction.delta,2),band(r.interaction)]))+
    note('同一图像的四个预测一起重采样。这项对照共用一个训练起点，比较到第 48 轮，占原方案 240 轮的五分之一。'))
}

function headPanel(rows){
  if(!rows?.length)return ''
  const description={'original->label':'C → 标签','original->distilled':'C → 蒸馏','label->distilled':'标签 → 蒸馏'}
  const samples=rows.flatMap(r=>Object.entries(r.pairs).map(([k,x])=>
    [r.epoch,description[k],x.gained,x.lost,n(x.delta,2),x.bounds.map(q=>n(q,2)).join(' 至 '),x.better+' / '+x.worse]))
  return panel('固定同一学生，只调整最后一层有用吗？','补充实验 · 只看原图',
    table(['训练终点','平均 C','按标签调整','按蒸馏调整','步幅 · 标签 / 蒸馏'],rows.map(r=>
      [r.epoch+' 轮',pct(r.top1.original),pct(r.top1.label),pct(r.top1.distilled),r.steps.label+' / '+r.steps.distilled]))+
    note('每次从同一轮的 C 出发。4 万张训练图决定方向，另 1 万张训练图选步幅。用全部测试图核对调整前后，这些成绩不含翻转。第 20 轮用于开发检查，第 24 和 48 轮沿用末段降低学习率的分支。')+
    '<details class="q-more"><summary>查看逐图改对、改错与变化区间</summary>'+
    table(['轮次','改动','改对','改错','净变化','中间 95%','进步 / 退步类别'],samples)+
    note('变化量单位为百分点。保留同一张图在两组的对应关系，按类别重采样 5,000 次。不同轮次共享训练过程。')+'</details>')
}

function studentPanel(records){
  if(!records?.length)return ''
  const labels={'A->B':'仅重估统计量','B->C':'再换平均参数','C->A':'直接保留原始学生','A->flipA':'原始学生加翻转','flipC->flipA':'两视图都用 · C 换为 A'}
  const rows=[]
  for(const r of records)for(const arm of ['linear','flat']){
    for(const key of Object.keys(labels)){
      const x=r.rows[arm][key]
      if(x)rows.push([r.epoch,arm==='linear'?'降低':'恒定',labels[key],numeral(x.gained),numeral(x.lost),n(x.delta,2),x.bounds.map(t=>n(t,2)).join(' 至 ')])
    }
  }
  return panel('交付原始学生，还是平均后的学生？','末四轮降低学习率 · 测试图 10,000 张',
     table(['轮次','原始 A','平均并校准 C','A 加翻转','C 加翻转'],records.map(r=>
        ['第 '+r.epoch+' 轮',pct(r.original),pct(r.averaged),pct(r.twoViews),pct(r.averageViews)]))+
     note('先比较同一行的前两列，再比较后两列。加翻转时，同一模型对原图和镜像各预测一次，再平均分类分数。每份原始学生都对过 62 个参数和缓冲区张量。')+
     '<details class="q-more"><summary>分开看校准、参数平均和翻转的影响</summary>'+
     table(['轮次','学习率','改动','改对','改错','净变化','重采样中间 95%'],rows)+
     note('重估统计量只使用训练图片。表中“直接保留”比较 C 换回 A，变化量以百分点计。区间反映图片差异，不能衡量换训练种子的波动。')+'</details>')
}

function adjustmentPanel(records){
  const reports=records?.filter(r=>r.adjusted)||[]
  if(!reports.length)return ''
  const rows=reports.flatMap(r=>['original','two_views'].map(k=>{
    const score=r.adjusted.views[k]
    return [r.epoch,k==='original'?'原图':'原图与镜像',r.adjusted.size,pct(score.before),pct(score.after),
      score.gained,score.lost,n(score.delta,2),score.bounds.map(t=>n(t,2)).join(' 至 ')]
  }))
  return panel('保留原始学生，只调最后一层','补充实验 · 训练集选择步幅',
    table(['轮次','推理方式','步幅','调整前','调整后','改对','改错','净变化','重采样中间 95%'],rows)+
    note('只改最后一个分类层。4 万张训练图确定方向，另外 1 万张训练图选择步幅，允许原样保留。每行的推理次数相同，净变化和区间以百分点计。第 24 轮用于探索，预先指定的主要比较是第 48 轮只看原图。'))
}

function orderPanel(rows){
  if(!rows?.length)return ''
  const measures=(r,k)=>{
    const s=r.views[k]
    return ['第 '+r.case+' 组',...s.top1.map(x=>pct(x)),n(s.schedule.delta,2),n(s.adjustment.delta,2),r.step]
  }
  const labels=['图片顺序与增强','恒定','末段降低','再调分类层','降低的收益','调整的收益','步幅']
  const detail=rows.flatMap(r=>['original','two_views'].flatMap(k=>['schedule','adjustment'].map(change=>{
    const x=r.views[k][change]
    return [r.case,k==='original'?'原图':'原图与镜像',change==='schedule'?'降低学习率':'再调分类层',x.gained,x.lost,n(x.delta,2),x.bounds.map(t=>n(t,2)).join(' 至 ')]
  })))
  return panel('换个顺序训练，收益还在吗？','第 24 轮 · 只换最后四轮的顺序和增强',
    table(labels,rows.map(r=>measures(r,'original')))+
    note('上表只看原图。两组都从同一个第 20 轮断点开始。组间换顺序和增强，组内保持一致。“降低的收益”比较恒定与末段降低两组。“调整的收益”比较末段降低组调整分类层前后。收益以百分点计。')+
    '<details class="q-more"><summary>查看两视图及逐图变化</summary>'+
    table(labels,rows.map(r=>measures(r,'two_views')))+table(['组别','推理方式','改动','改对','改错','净变化','重采样中间 95%'],detail)+
    note('两组共享原始训练起点和 10,000 张测试图。区间按真实类别内配对重采样计算，不能估计重新初始化后的波动。')+'</details>')
}

function reflectionPanel(rows){
  if(!rows?.length)return ''
  const label={'24':'24 轮 · 原顺序','24-1':'24 轮 · 组 1','24-2':'24 轮 · 组 2','48':'48 轮 · 主对照'}
  const measures={training:'拟合加镜像 · 单次推理',training_two:'拟合加镜像 · 两次推理',
    inference_L:'原图拟合 · 加镜像推理',inference_M:'镜像拟合 · 加镜像推理',one_vs_two:'原图拟合双次 → 镜像拟合单次'}
  const detail=rows.flatMap(r=>Object.entries(measures).map(([tag,desc])=>{
    const x=r.changes[tag]
    return [label[r.condition],desc,x.gained,x.lost,n(x.delta,2),x.bounds.map(t=>n(t,2)).join(' 至 ')]
  }))
  const primary=rows.find(x=>x.condition==='48').changes.training
  return panel('在训练时用镜像，单次推理能否获益？','只调整学生的分类层',
    note('两组使用相同的 4 万张训练图。第二组在拟合时为每张图加一份水平镜像，仍用相同的 1 万张训练原图选择步幅。下表前两项成绩只看原图，后两项再加一次镜像推理。')+
    table(['条件','原图拟合','加镜像拟合','原图拟合 · 双次','加镜像拟合 · 双次','单次收益'],rows.map(r=>
       [label[r.condition],...r.top1.map(pct),n(r.changes.training.delta,2)]))+
    note('第 48 轮单次推理时，拟合加入镜像，改对 '+primary.gained+' 张，改错 '+primary.lost+' 张，净变化 '+n(primary.delta,2)+' 个百分点。所有条件共用 10,000 张测试图片。')+
    '<details class="q-more"><summary>按相同图片检查训练和推理效果</summary>'+
    table(['条件','比较','改对','改错','净变化','中间 95%'],detail)+
    table(['条件','双次减单次的训练收益差','中间 95%'],rows.map(r=>
      [label[r.condition],n(r.delta,2),r.bounds.map(t=>n(t,2)).join(' 至 ')]))+
    note('比较按每张图的四次对错联合计数，变化量单位均为百分点。区间来自类别内重采样，不代表换训练种子的波动。')+'</details>')
}

function teacherPanel(d){
  if(!d)return ''
  const label={all:'全部图片',miss_A:'原始学生分错',miss_four:'四种做法都错'}
  const rows=Object.entries(label).map(([k,s])=>[s,numeral(d[k].n),...d[k].teacher.map(numeral),numeral(d[k].same_wrong)])
  const r=d.miss_four
  const different=d.all.teacher[0]-d.miss_A.teacher[0]
  const opposite=d.all.student[0]-different
  return panel('学生一直分错的图，教师能分对多少？','固定第 60 轮学生 · 训练结束后分析',
    table(['图片范围','张数','教师第 1','教师第 2 至 5','教师前五以外','师生同错一类'],rows)+
    note('列标题中的名次指真实类别在教师预测中的位置。最后一列属于教师未排对第一名的图片，和前面几列有重叠。教师只看原图。')+
    note('四种做法都错的 '+numeral(r.n)+' 张中，教师分对 '+numeral(r.teacher[0])+' 张，其中 '+numeral(r.table[1][0])+' 张在原始学生处排第 2 至 5 名。全部图片中也有 '+numeral(opposite)+' 张原始学生分对、教师分错。两者的差异不能直接换算成可提高的准确率。')+
    '<details class="q-more"><summary>查看共同错例中真实类别的名次</summary>'+
    table(['原始学生','教师第 1','教师第 2 至 5','教师前五以外'],[1,2].map(j=>[j===1?'第 2 至 5':'前五以外',...r.table[j].map(numeral)]))+
    note('四种做法分别为原始学生、调整分类层、翻转推理、调整后翻转推理。这里只比较已冻结的预测，不参与调参。')+'</details>')
}

function lengthPanel(d){
  if(!d)return ''
  const names={'48':'48 轮 · 末 4 轮降','short':'60 轮 · 末 4 轮降','long':'60 轮 · 末 12 轮降'}
  if(!d.scores){
    return panel('延长至 60 轮，何时开始降低学习率？','同一恒定组第 48 轮断点',
      ['short','long'].map(k=>{
        const r=d.progress[k]
        return note(names[k]+' · '+(r?(r.frozen?'已固定权重':'第 '+r.epoch+' 轮')+' · '+numeral(r.updates)+' / 9,384 次更新':'等待记录'))+
          finish(r?.updates||0,9384)
      }).join('')+note('两组都完成训练、固定分类层并重放全部测试后才显示对比成绩。'))
  }
  const code={A:'原始 · 单次',L:'调整 · 单次',A2:'原始 · 双次',L2:'调整 · 双次'}
  const p=d.changes['short.A->long.A']
  const change=(x)=>n(x,2)
  const span=(x)=>x.bounds.map(change).join(' 至 ')
  const details=Object.entries(d.changes).map(([k,x])=>{
    const [left,right]=k.split('->').map(a=>a.split('.'))
    const who=left[0]===right[0]?names[left[0]]:names[right[0]]+' 减 '+names[left[0]]
    const how=left[1]===right[1]?code[left[1]]:code[right[1]]+' 减 '+code[left[1]]
    return [who,how,x.gained,x.lost,change(x.delta),span(x)]
  })
  return panel('末段学习率下降多长时间？','共同起点 · 训练到第 60 轮',
    table(['训练方案',...Object.values(code)],['48','short','long'].map(k=>
      [names[k],...Object.keys(code).map(m=>pct(d.scores[k+'.'+m]))]))+
    note('主比较只用第 60 轮原始学生和原图。从末 4 轮改为末 12 轮降低学习率，改对 '+p.gained+' 张，改错 '+p.lost+' 张。差值为 '+change(p.delta)+' 个百分点，重采样中间 95% 为 '+span(p)+'。')+
    note('调整只用训练图片，双次推理增加一次水平翻转。第 48 轮那行是此前的末段降低组。新训练从另一条恒定学习率的第 48 轮断点继续。')+
    '<details class="q-more"><summary>查看 60 轮与 48 轮逐图比较</summary>'+
    table(['训练条件','推理与调整','改对','改错','差值','中间 95%'],details)+
    note('每次按真实类别重采样 10,000 张图片，共 5,000 次。差值单位为百分点，只反映当前学生对图片组成的敏感程度。')+'</details>')
}

function studentStats(d,v){
  if(d.lengthStudy?.scores){
    const s=d.lengthStudy.scores
    const delta=d.lengthStudy.changes['short.A->long.A'].delta
    return stats([['末 4 轮降低',pct(s['short.A']),'第 60 轮 · 原始学生 · 单次'],
      ['末 12 轮降低',pct(s['long.A']),'第 60 轮 · 原始学生 · 单次'],
      ['主比较',n(delta,2)+' 个百分点','末 12 轮减末 4 轮']])
  }
  const latest=d.duration?.length?d.extended:d.budget
  if(!latest)return stats([['完整轮次',ratio(Math.floor(d.updates/782),20),'每轮覆盖 50,000 张训练图片'],['原始学生 A',pct(v?.A),v?'第 '+v.epoch+' 轮测试':'按预定轮次评估'],['参数平均后 C',pct(v?.C),v?'第 '+v.epoch+' 轮测试':'校准后再测试']])
  const epoch=latest===d.extended?48:24
  const s=latest.scores
  const delivery=d.students?.find(t=>t.epoch===epoch)
  if(delivery?.adjusted){
    const x=delivery.adjusted.views
    return stats([['原始学生',pct(x.original.before),'第 '+epoch+' 轮 · 末四轮降低学习率'],
      ['调整分类层',pct(x.original.after),'同一个学生 · 每张图推理一次'],
      ['调整后再加镜像',pct(x.two_views.after),'同一个学生 · 每张图推理两次']])
  }
  return stats([['恒定学习率 · A',pct(s['flat-A']),'第 '+epoch+' 轮 · 只看原图'],
    ['末四轮降低 · A',pct(s['linear-A']),'第 '+epoch+' 轮 · 只看原图'],
    delivery?['末四轮降低 · A 加翻转',pct(delivery.twoViews),'同一个学生 · 每张图推理两次']:
      ['末四轮降低 · C',pct(s['linear-C']),'第 '+epoch+' 轮 · 平均后校准']])
}

function dkd(d){
  const v=d.results.at(-1)
  const group={'A->B':'统计量校准','B->C':'参数平均','A->C':'校准和平均','C->flip-C':'平均模型加翻转'}
  const sensitivity=d.results.flatMap(r=>(r.pairs||[]).map(x=>[r.epoch,group[x.tag],x.gain,x.loss,n(x.delta,2),x.bounds.map(t=>n(t,2)).join(' 至 '),x.classes.join(' / ')]))
  const rows=d.results.map(r=>[r.epoch===5?'第 5 轮 · 中间':'第 20 轮 · 主终点',pct(r.A),pct(r.B),pct(r.C),n(r.C-r.B,2)+' 个百分点'])
  return section(d.lengthStudy?'什么时候降低学习率，学生分得更准？':d.budget?'最后四轮怎样训练，学生分得更准？':'相同训练量下，参数平均有效吗？','在 CIFAR-100 上分别观察学习率、训练时长和推理方式的影响。Top-1 是第一预测类别正确的比例，越高越好。主实验和补充实验共享训练起点。每个终点用相同的测试图逐张核对。'+
     (d.budget?' 下方先列最近一次完成配对核验的训练终点。':''),
     studentStats(d,v)+
     lengthPanel(d.lengthStudy)+
     teacherPanel(d.teacher)+
     adjustmentPanel(d.students)+
     studentPanel(d.students)+
     (d.budget?budgetPanel(d.budget):continuation(d.continuation))+
     horizonPanels(d)+
     orderPanel(d.orders)+
     reflectionPanel(d.reflection)+
     headPanel(d.heads)+
     panel('学生模型训练',numeral(d.updates)+' / 15,640 次更新',finish(d.updates,15640)+note('从第 1 轮状态继续，教师参数保持冻结。这里仅覆盖原方案 240 轮中的前 20 轮。'))+
     panel('全量测试 Top-1','每组 10,000 张图片',rows.length?table(['冻结位置','A · 原始','B · 重新校准','C · 平均后校准','C 相对 B'],rows):note('第 5 轮和第 20 轮分别固定三个版本的权重，重放全部分类分数后才显示结果。'))+
     (v?panel('同一批图片对照','第 '+v.epoch+' 轮',note('和 B 相比，C 多答对 '+numeral(v.gained)+' 张，同时有 '+numeral(v.lost)+' 张从正确变为错误。净变化 '+(v.gained-v.lost)+' 张。')):'')+
     (d.results.some(r=>r.flip)?panel('原图与水平翻转后的分类分数取平均','额外一次前向',
        table(['轮次','A · 两视图','B · 两视图','C · 两视图','C 相对单视图'],d.results.filter(r=>r.flip).map(r=>[r.epoch,pct(r.flip.A),pct(r.flip.B),pct(r.flip.C),n(r.flip.C-r.C,2)+' 个百分点']))):'')+
     (sensitivity.length?panel('哪些改动让同一张图从错变对？','变化量与区间均为百分点',
        table(['轮次','改动','改对','改错','净变化','重采样中间 95%','改善 / 持平 / 下降类别'],sensitivity)+
        note('在每个真实类别内抽取相同数量的图片，重复 5,000 次。这只说明对图片组成的敏感程度。最后一列统计 100 个类别中准确率变化的方向。')):'')+
     (d.curve?.length?panel('逐轮训练记录','训练集 · 每轮 50,000 张',
        '<div class="q-compare">'+d.curve.map((x,i)=>'<div class="q-score"><span>第 '+(i+1)+' 轮</span><div><i style="width:'+x+'%"></i></div><strong>'+pct(x)+'</strong></div>').join('')+'</div>'+note('条形图显示训练集 Top-1。每个批次按当时的学生参数记录，不代表独立测试成绩。')):'')+
     note('B 和 C 使用相同的 8,192 张未增强训练图片重新估计批归一化统计量。这里只观察一条训练轨迹。AutoReproduce 表 7 的 DKD 参考准确率为 74.56%。原作者设置训练 240 轮，本机的短程成绩另列。'))
}

export function qualityPage(data,tab,tasks,chosen){
  const body=tab==='traffic'?traffic(data.traffic,chosen):tab==='dkd'?dkd(data.dkd):tab==='retrieval'?retrieval(data.retrieval):tab==='transfer'?transfers(data.transfer):agent(data.agent,data.course)
  const links=local(['agent','transfer'].includes(tab)?[['traffic-reconnect','注意力重连'],['dkd-reconnect','损失梯度重连'],['traffic-gradient','注意力在线修复'],['dkd-gradient','损失在线修复']]:tab==='traffic'?[['traffic-repair','查看原始 Traffic 任务']]:tab==='retrieval'?[['traffic-repair','核对 Traffic 原文'],['dkd-recovery','核对 DKD 原文']]:[['dkd-recovery','查看原始 DKD 任务']],tasks)
  const nav=tabs.map(([name,title])=>`<a href="#research/quality/${name}" ${tab===name?'aria-current="page"':''}>${title}</a>`).join('')
  return `<article id="quality-view"><div class="q-switch"><nav aria-label="实验类型">${nav}</nav><span>${data.mode==='local'?'本机记录':'随仓库发布的记录'} · CPU</span></div>${body}<div class="q-links">${links}<a href="/api/quality" download="quality-overview.json">下载实验摘要 ${icon('download',15)}</a></div></article>`
}
