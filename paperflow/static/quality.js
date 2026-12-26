import {icon} from './ui.js'

const tabs=[['agent','验证与修复'],['traffic','Traffic 预测'],['dkd','DKD 分类']]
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

function agent(d){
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
  return section('验证器能拦住哪些错误？','用同一份实现比较原流程、加入梯度检查后的流程，以及允许局部重连的流程。只有重新通过全部检查才记录为修复成功。',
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

function traffic(d,chosen){
  const dev=d.curves.filter(x=>x.seed===2026)
  const w=d.winner
  const key=r=>[r.seed,r.width,r.schedule].join('-')
  const current=d.curves.find(x=>key(x)===chosen)||d.curves.find(x=>!x.frozen&&x.raw.length)||dev.find(x=>x.width===w?.width&&x.schedule===w?.schedule)||d.curves.filter(x=>x.raw.length).at(-1)||dev.at(-1)
  const curveLink=r=>`<a href="#research/quality/traffic/${key(r)}" ${r===current?'aria-current="true"':''}>${label(r)}</a>`
  const done=dev.filter(x=>x.frozen).length
  const rows=d.curves.map(r=>[r.seed,curveLink(r),ratio(r.raw.length,10),r.raw.length?n(Math.min(...r.raw)):'—',r.ema.length?n(Math.min(...r.ema)):'—',r.frozen?'已冻结':'记录中'])
  const results=d.results.map(r=>[r.seed+(r.seed===2026?' · 开发':' · 确认'),n(r.baseline,7),n(r.selected,7),pct(100*(1-r.selected/r.baseline)),ratio(r.better,3413)])
  return section('哪种配置能降低预测误差？','用过去 96 小时预测未来 96 小时。开发阶段只看验证集，选定配置后再用两个新种子做配对确认。MSE 越低越好。',
    stats([['开发配置已冻结',ratio(done,5),'每种配置各训练 10 轮'],['验证选定配置',w?'D'+w.width:'待定',w?(w.mode==='raw'?'普通参数':'指数平均')+' · '+(w.schedule==='late'?'后期减半':'恒定学习率'):'所有配置完成后再选择'],['已核对测试结果',ratio(results.length,3),'每组覆盖 3,413 个测试窗口']])+
    (current?panel('验证 MSE 随轮次变化',current.seed+' · '+label(current),curvePlot(current)):'')+
    panel('验证集比较','点击模型名称切换曲线 · 最低 MSE',rows.length?table(['种子','模型与学习率','轮次','普通参数','指数平均','状态'],rows):note('尚无训练记录。'))+
    panel('独立测试结果','按种子配对',results.length?table(['种子','基线 MSE','所选 MSE','误差降幅','改善窗口'],results):note('尚无通过核验的配对测试结果。验证集分数不会填入测试栏。'))+
    note('D 表示隐藏宽度。后期减半从第 7 轮开始。每个窗口保留全部 862 个变量用于验证和测试，按训练集统计量标准化。重叠窗口不视为独立重复实验。'))
}

function dkd(d){
  const v=d.results.at(-1)
  const rows=d.results.map(r=>[r.epoch===5?'第 5 轮 · 中间':'第 20 轮 · 主终点',pct(r.A),pct(r.B),pct(r.C),n(r.C-r.B,2)+' 个百分点'])
  return section('相同训练量下，参数平均有效吗？','使用 CIFAR-100 的同一条学生训练轨迹，分别核对统计量校准和指数移动平均的影响。Top-1 表示第一预测类别正确的比例，越高越好。',
     stats([['完整轮次',ratio(Math.floor(d.updates/782),20),'每轮覆盖 50,000 张训练图片'],['原始学生 A',pct(v?.A),v?'第 '+v.epoch+' 轮测试':'按预定轮次评估'],['参数平均后 C',pct(v?.C),v?'第 '+v.epoch+' 轮测试':'校准后再测试']])+
     panel('学生模型训练',numeral(d.updates)+' / 15,640 次更新',finish(d.updates,15640)+note('从第 1 轮状态继续，教师参数保持冻结。这里仅覆盖原方案 240 轮中的前 20 轮。'))+
     panel('全量测试 Top-1','每组 10,000 张图片',rows.length?table(['冻结位置','A · 原始','B · 重新校准','C · 平均后校准','C 相对 B'],rows):note('第 5 轮和第 20 轮分别固定三个版本的权重，重放全部分类分数后才显示结果。'))+
     (v?panel('同一批图片对照','第 '+v.epoch+' 轮',note('和 B 相比，C 多答对 '+numeral(v.gained)+' 张，同时有 '+numeral(v.lost)+' 张从正确变为错误。净变化 '+(v.gained-v.lost)+' 张。')):'')+
     note('B 和 C 使用相同的 8,192 张未增强训练图片重新估计批归一化统计量。测试分数不参与选轮或调整参数。这里只观察一条训练轨迹。'))
}

export function qualityPage(data,tab,tasks,chosen){
  const body=tab==='traffic'?traffic(data.traffic,chosen):tab==='dkd'?dkd(data.dkd):agent(data.agent)
  const links=local(tab==='agent'?[['traffic-reconnect','注意力重连'],['dkd-reconnect','损失梯度重连'],['traffic-gradient','注意力在线修复'],['dkd-gradient','损失在线修复']]:tab==='traffic'?[['traffic-repair','查看原始 Traffic 任务']]:[['dkd-recovery','查看原始 DKD 任务']],tasks)
  const nav=tabs.map(([name,title])=>`<a href="#research/quality/${name}" ${tab===name?'aria-current="page"':''}>${title}</a>`).join('')
  return `<article id="quality-view"><div class="q-switch"><nav aria-label="实验类型">${nav}</nav><span>${data.mode==='local'?'本机记录':'随仓库发布的记录'} · CPU</span></div>${body}<div class="q-links">${links}<a href="/api/quality" download="quality-overview.json">下载实验摘要 ${icon('download',15)}</a></div></article>`
}
