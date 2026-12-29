import {esc,api,icon} from './ui.js'

const modes = {
  spread:['分章等距','尽量在方法和实验章节中均匀取段。'],
  mechanism:['方法优先','在分章等距的总词数内，尽量多读方法章节。标记“新增”的段落可用于补读。核对训练和评价设置时请同时查看分章等距目录。'],
  within:['分章择段','保留章节分布，在每个区间里用训练好的模型选一段。'],
  detail:['公式与细节','优先寻找定义、公式、训练设置和评估细节。'],
  learned:['全文择段','用英文论文中已标注的证据位置训练排序模型，预测哪些位置值得先读。'],
  limited:['全文择段 · 限词数','按预测得分从高到低选段，总词数不超过当前论文的全文等距方案。'],
  uniform:['全文等距','在整篇论文中等距取段，作为比较的起点。']
}
const roles = {other:'正文',method:'方法',experiment:'实验'}

export function openReading(job, show, get, current) {
  const choices = Object.entries(modes).map(([k,v])=>'<option value="'+k+'">'+v[0]+'</option>').join('')
  show('初读论文', '<p>按页浏览原文，选段时只看论文。请打开 PDF 核对公式与上下文。</p>'+
    '<div class="context-picks"><label>选段方式<select data-first-mode>'+choices+'</select></label>'+
    '<label>阅读位置<select data-first-position disabled></select></label></div>'+
    '<div data-first-material aria-live="polite" data-ranked-passages></div>'+
    '<div class="control"><button type="button" class="secondary" data-first-prev>上一段</button>'+
    '<button type="button" class="secondary" data-first-next>下一段</button></div>'+
    '<p class="space">在本机选段，最多 15 段。未使用实验规格、代码或答案。目录供浏览，不改变验证结果和训练许可。</p>')
  const find=k=>document.querySelector('#dialog [data-first-'+k+']')
  const mode=find('mode'), pick=find('position'), view=find('material')
  const prev=find('prev'),next=find('next')
  let data,seq=0
  function select(position) {
    const rows=data.passages, entry=rows[position]
    if(!entry)return
    pick.value=String(position)
    prev.disabled=position===0
    next.disabled=position===rows.length-1
    const cap=['limited','mechanism'].includes(data.method)?'，上限 '+data.reference_words.toLocaleString('zh-CN')+' 词':''
    const section=['spread','within','detail','mechanism'].includes(mode.value)&&!data.annotated_sections?' 未识别到完整的章节，请结合全文核对。':''
    const caution=['learned','limited'].includes(data.method)?'<p>该模型在四篇课程论文上偏向实验设置，未找到 20 条参考短语中的任何一条。核对方法时请同时查看分章等距或公式与细节。</p>':''
    view.innerHTML='<p>'+modes[data.method][1]+section+'</p>'+caution+
      '<small>从 '+data.windows+' 段中选择 '+rows.length+' 段 · 共 '+data.words.toLocaleString('zh-CN')+' 词'+cap+'</small>'+
      '<ol><li><div><a target="_blank" rel="noopener" href="'+api(job)+'/paper#page='+entry.page+'">PDF 第 '+entry.page+' 页 '+icon('external',13)+'</a>'+
      '<small>'+(entry.added?'新增 · ':'')+roles[entry.section]+' · 从本页第 '+(1+entry.offset)+' 词起</small></div>'+
      '<p lang="en" data-first-text>'+esc(entry.text)+'</p></li></ol>'
  }
  async function load() {
    const ticket=++seq, key=mode.value
    const visible=()=>ticket===seq&&view.isConnected&&view.closest('dialog')?.open&&current()===job.id
    pick.replaceChildren()
    pick.disabled=prev.disabled=next.disabled=true
    view.textContent='正在本机读取论文…'
    try{
      const result=await(await get(api(job)+'/first-read/'+encodeURIComponent(key))).json()
      if(!visible())return
      if(result.method!==key||result.paper!==job.input_files.paper.sha256||result.training_authorized!==false||!result.passages?.length)throw Error('论文版本不一致，请刷新后再试。')
      data=result
      data.passages.forEach((row,i)=>pick.add(new Option((i+1)+' / '+data.passages.length+' · 第 '+row.page+' 页 · '+roles[row.section]+(row.added?' · 新增':''),String(i))))
      pick.disabled=false
      select(0)
    }catch(e){if(visible())view.textContent=e.message}
  }
  prev.onclick=()=>select(pick.selectedIndex-1)
  next.onclick=()=>select(pick.selectedIndex+1)
  pick.onchange=()=>select(pick.selectedIndex)
  mode.onchange=load
  load()
}
