const $=id=>document.getElementById(id)
const pct=x=>(x*100).toFixed(1)+'%'
const num=x=>Number(x).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2})
const online=location.protocol==='http:'&&location.port==='8788'
let m,cut,page=0,filtered=[],timer=null,cursor=0
function add(parent,tag,text,cls=''){
  const el=document.createElement(tag)
  el.textContent=text;el.className=cls;parent.append(el)
  return el
}
function tab(id){
  for(const b of document.querySelectorAll('nav button')){
    $(b.dataset.tab).hidden=b.dataset.tab!==id
    b.classList.toggle('active',b.dataset.tab===id)
  }
  if(id==='queue')queue()
  if(id!=='live')stop()
  $('model').hidden=(id==='live'&&online)||id==='stress'
  $('split').hidden=id==='stress'
  $('source').hidden=id==='stress'
}
for(const b of document.querySelectorAll('nav button'))b.onclick=()=>tab(b.dataset.tab)
$('source').textContent=data.source+' · '+data.rows.length.toLocaleString()+' test cases'
$('split').textContent='Chronological split · '+data.split.join(' / ')+'  (train / validation / test)'
data.models.forEach((model,i)=>{
  add($('model'),'option',model.name).value=i
  const row=add($('models'),'tr','')
  for(const x of [model.name,model.cut/100,model.validationCost,model.ap.toFixed(3),model.auc.toFixed(3),pct(model.precision),pct(model.recall),model.f1.toFixed(3),model.seconds+' s'])add(row,'td',x)
})
$('winner').textContent='Lowest validation cost · '+data.models[data.default].name
$('model').value=data.default
function choose(){
  m=data.models[+$('model').value]
  $('threshold').value=m.cut
  $('detail').hidden=true
  $('feed').replaceChildren()
  stop();cursor=0
  overview()
  if(!$('queue').hidden)queue()
}
$('model').onchange=choose
$('reset').onclick=choose
$('threshold').oninput=overview
function overview(){
  cut=+$('threshold').value/100
  $('cut').textContent=cut.toFixed(2)
  $('policy').textContent=+($('threshold').value)===m.cut?'Validation cutoff · lowest weighted cost on validation data.':'Exploration only · this cutoff was changed after seeing the test set.'
  const counts=[0,0,0,0],bins=Array(100).fill(0)
  m.scores.forEach((score,i)=>{
    counts[2*data.rows[i][3]+Number(score>=cut)]++
    bins[Math.min(99,Math.floor(score*100+1e-10))]++
  })
  const [tn,fp,fn,tp]=counts
  $('cards').replaceChildren()
  const labels=[['Flagged',tp+fp,'of '+data.rows.length+' transactions'],['Precision',pct(tp/Math.max(tp+fp,1)),'fraud among flagged'],['Recall',pct(tp/(tp+fn)),tp+' of '+(tp+fn)+' detected'],['F1 score',(2*tp/(2*tp+fp+fn)).toFixed(3),'precision / recall balance']]
  for(const [name,value,note] of labels){
    const card=add($('cards'),'div','','stat')
    add(card,'small',name);add(card,'b',value);add(card,'span',note)
  }
  $('matrix').replaceChildren()
  ;['Legitimate · allowed','Legitimate · flagged','Fraud · missed','Fraud · flagged'].forEach((text,i)=>{
    const box=add($('matrix'),'div',text,i===1||i===2?'err':'')
    add(box,'strong',counts[i])
  })
  $('cost').textContent='Weighted cost · '+(8*fn+fp)+' units = 8 × '+fn+' misses + '+fp+' false alarms'
  $('hist').replaceChildren()
  const max=Math.log1p(Math.max(...bins))
  bins.forEach((count,i)=>{
    const bar=add($('hist'),'div','')
    bar.style.height=100*Math.log1p(count)/max+'%'
    bar.style.background=i>=+$('threshold').value?'#de7552':'#6170cd'
    bar.title=(i/100).toFixed(2)+' to '+((i+1)/100).toFixed(2)+' · '+count
  })
}
const journal=[]
function drawJournal(){
  $('notes').replaceChildren()
  for(const line of journal)add($('notes'),'p',line)
}
$('erase').onclick=()=>{journal.length=0;drawJournal()}
function detail(i){
  const panel=$('detail'),e=m.effects[i],r=data.rows[i]
  panel.hidden=false;panel.replaceChildren()
  add(panel,'h2','Event '+r[0]+' · '+m.name+' · score '+m.scores[i].toFixed(4))
  if(e){
    add(panel,'p','Interventional SHAP · reference '+e.base.toFixed(4)+' + signed contributions = model score. Feature effects describe this prediction, not causes.')
    const max=Math.max(.00001,...e.effects.map(Math.abs))
    e.effects.map((v,j)=>[v,j]).sort((a,b)=>Math.abs(b[0])-Math.abs(a[0])).forEach(([v,j])=>{
      const box=add(panel,'div','','effect'),head=add(box,'div','','head')
      add(head,'span',data.names[j]+' · '+num(e.features[j]))
      add(head,'strong',(v>=0?'+':'')+v.toFixed(4),v>=0?'warn':'safe')
      const bar=add(add(box,'div','','bar'),'div','')
      bar.style.width=100*Math.abs(v)/max+'%'
      bar.style.background=v>=0?'#dc714a':'#15977f'
    })
  }else add(panel,'p',Object.keys(m.effects).length?'Explanations are precomputed for the 12 highest scores. Choose “With explanation” in the case filter.':'Attributions are unavailable for this feature set.')
  const action=add(panel,'select','')
  for(const q of ['Escalate','Clear','Investigate'])add(action,'option',q)
  const note=add(panel,'input','');note.placeholder='Review note';note.maxLength=200
  add(panel,'button','Save review','primary').onclick=()=>{
    journal.unshift(new Date().toISOString()+' · #'+i+' · '+m.name+' · '+action.value+' · '+note.value)
    drawJournal();note.value=''
  }
  panel.scrollIntoView({behavior:'smooth',block:'nearest'})
}
function queue(){
  page=0
  $('detail').hidden=true
  const q=$('query').value.toLowerCase(),filter=$('filter').value
  filtered=m.scores.map((_,i)=>i).filter(i=>{
    const [t,user,,truth]=data.rows[i],flag=m.scores[i]>=cut
    return (t+' '+user).toLowerCase().includes(q)&&({all:true,review:flag,fp:flag&&!truth,fn:!flag&&truth,explain:!!m.effects[i]})[filter]
  }).sort((a,b)=>m.scores[b]-m.scores[a])
  draw()
}
function draw(){
  $('cases').replaceChildren()
  $('queueinfo').textContent=filtered.length+' matches · '+m.name+' · cutoff '+cut.toFixed(2)+' · highest scores first'
  for(const i of filtered.slice(page*10,page*10+10)){
    const [t,user,amount,truth]=data.rows[i],flag=m.scores[i]>=cut,row=add($('cases'),'tr','')
    for(const val of [t,user,num(amount),m.scores[i].toFixed(4)])add(row,'td',val)
    add(row,'td',flag?'Review':'Allow',flag?'warn':'safe')
    add(row,'td',truth?'Fraud':'Legitimate')
    add(add(row,'td',''),'button',m.effects[i]?'SHAP':'View').onclick=()=>detail(i)
  }
  $('page').textContent=(page+1)+' / '+Math.max(1,Math.ceil(filtered.length/10))
  $('prev').disabled=page===0;$('next').disabled=(page+1)*10>=filtered.length
}
$('prev').onclick=()=>{page--;draw()}
$('next').onclick=()=>{page++;draw()}
$('query').oninput=queue;$('filter').onchange=queue
$('inspect').onclick=()=>{$('filter').value='review';$('query').value='';tab('queue')}
$('download').onclick=()=>{
  const rows=filtered.map(i=>({event:data.rows[i],score:m.scores[i],review:m.scores[i]>=cut}))
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([JSON.stringify({source:data.source,model:m.name,cut,rows})],{type:'application/json'}))
  a.download='deepguard-cases.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Start replay'}
function feed(event){
  const row=document.createElement('tr')
  for(const v of event)add(row,'td',v)
  $('feed').prepend(row)
  if($('feed').children.length>20)$('feed').lastChild.remove()
}
$('play').onclick=()=>{
  if(timer)return stop()
  $('play').textContent='Pause'
  timer=setInterval(()=>{
    const [t,u,a]=data.rows[cursor],s=m.scores[cursor]
    feed([t,u,num(a),s.toFixed(4),s>=cut?'Review':'Allow'])
    if(++cursor>=data.rows.length){cursor=0;stop()}
  },1000)
}
if(online){
  fetch('/config').then(r=>r.json()).then(c=>$('note').textContent='Random forest · validation cutoff '+c.cut.toFixed(2)+' · Enter account, amount and device ID. Use fictional records.').catch(()=>{})
  $('mode').textContent='Local scoring stream'
  $('note').textContent='Random forest · training split only · validation cutoff '+(data.models[0].cut/100).toFixed(2)+' · fields are account, amount and device ID. Use fictional records.'
  $('form').hidden=false;$('play').hidden=true
  $('form').onsubmit=async e=>{
    e.preventDefault()
    try{
      const body=JSON.stringify({account:$('account').value,amount:+$('amount').value,device:+$('device').value})
      const r=await fetch('/score',{method:'POST',headers:{'Content-Type':'application/json'},body})
      if(!r.ok)throw Error()
      $('message').textContent='Event scored'
    }catch{$('message').textContent='Could not score event. Check input and server.'}
  }
  setInterval(async()=>{
    if($('live').hidden)return
    try{
      const stats=await (await fetch('/drift')).json()
      $('drift').textContent=stats.psi===null?'Score drift · '+stats.count+' / 50 minimum events':'Score PSI vs validation · '+stats.psi.toFixed(3)+' · latest '+stats.count+' events'
      const rows=await (await fetch('/events',{cache:'no-store'})).json()
      $('feed').replaceChildren()
      for(const [t,u,a,s,review] of rows)feed([t,u,num(a),s.toFixed(4),review?'Review':'Allow'])
    }catch{$('message').textContent='Feed disconnected'}
  },1000)
}
choose()

if(data.shift){
  $('stressTab').hidden=false
  const methods={amount:'Amount',frozen:'Frozen',recent:'Rolling',delayed:'Delayed'}
  const sum=(rows,key)=>rows.reduce((a,r)=>a+r[key],0)
  const signed=n=>(n>0?'+':'')+n
  function drawStress(){
    const rows=data.shift.filter(r=>r.shift===($('scenario').value==='change')&&r.budget===parseInt($('budget').value,10))
    const group=key=>rows.filter(r=>r.method===key)
    const totals=Object.keys(methods).map(key=>({key,caught:sum(group(key),'caught')}))
    const caught=key=>sum(group(key),'caught')
    const fraud=sum(group('amount'),'fraud'),reviews=sum(group('amount'),'reviewed')
    $('capacity').textContent=reviews.toLocaleString('en-US')+' reviews per method across 12 streams. '+fraud.toLocaleString('en-US')+' frauds in 36,000 events.'
    $('ranked').replaceChildren()
    $('batches').replaceChildren()
    for(const {key,caught:tp} of totals.sort((a,b)=>b.caught-a.caught)){
      const head=add($('ranked'),'div','','head')
      add(head,'b',methods[key]+' · '+tp+' caught')
      add(head,'small',pct(tp/fraud)+' recall / '+pct(tp/reviews)+' precision')
      const bar=add($('ranked'),'div','','track')
      add(bar,'div','').style.width=pct(tp/fraud)
    }
    for(const [key,title] of Object.entries(methods)){
      const tr=add($('batches'),'tr','')
      add(tr,'th',title)
      for(let start=3000;start<6000;start+=500){
        const batch=group(key).filter(r=>r.start===start)
        const value=sum(batch,'caught')/sum(batch,'fraud')
        const cell=add(tr,'td',pct(value))
        cell.style.backgroundColor='hsl(213 56% '+(97-value*90)+'%)'
        cell.style.color=value>.48?'white':'#142642'
      }
    }
    const gains=Array.from({length:12},(_,seed)=>{
      const bySeed=k=>sum(group(k).filter(r=>r.seed===seed),'caught')
      return bySeed('recent')-bySeed('frozen')
    })
    $('difference').textContent=signed(caught('recent')-caught('frozen'))+' cases'
    $('paired').textContent='Rolling caught more fraud in '+gains.filter(n=>n>0).length+' of 12 streams. Differences ranged from '+signed(Math.min(...gains))+' to '+signed(Math.max(...gains))+' cases per stream.'
    $('lag').textContent='With labels delayed by 1,000 events, the change versus immediate feedback was '+signed(caught('delayed')-caught('recent'))+' cases.'
  }
  $('scenario').onchange=$('budget').onchange=drawStress
  drawStress()
}
