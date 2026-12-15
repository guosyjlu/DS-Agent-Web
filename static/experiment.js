/* Analysis identifies the requested fields. All plotted values come from the run journal. */
const experimentView = {key:'', metric:'', parent:'', detail:'', live:false};
function numberLabel(value){
  if(!Number.isFinite(value))return '—';
  if(value!==0&&(Math.abs(value)<.0001||Math.abs(value)>=1e6))return value.toExponential(3);
  return String(Number(value.toPrecision(6)));
}
function elapsed(s){
  if(!Number.isFinite(s))return '—';
  const n=Math.max(0,Math.round(s));return n<60?n+'s':Math.floor(n/60)+'m '+n%60+'s';
}
let runTick;
function setRunTimer(since){
  clearTimeout(runTick);
  const timer=$('runTimer');
  timer.hidden=!Number.isFinite(since);
  if(timer.hidden){timer.textContent='';return;}
  // Recalculate from GPU admission time after tab suspension, reloads and task switches.
  function tick(){
    const ms=Math.max(0,Date.now()-since*1000);
    const seconds=Math.floor(ms/1000);
    timer.textContent=Math.floor(seconds/60)+'m '+String(seconds%60).padStart(2,'0')+'s';
    runTick=setTimeout(tick,1000-ms%1000);
  }
  tick();
}
function duration(v){
  const start=v.start??v.estimated_start;
  if(!Number.isFinite(start)||!Number.isFinite(v.end)||v.end<start)return '—';
  const value=v.end-start<1?'Under 1s':elapsed(v.end-start);
  return Number.isFinite(v.start)?value:'About '+value;
}
function recommendation(run){
  const spec=Object.values(run.analysis||{}).find(a=>a.primary)?.primary;
  if(!spec)return null;
  const choices=(run.rounds||[]).flatMap(v=>{
    const k=Object.keys(v.validation||{}).find(k=>k.toLowerCase()===spec.name.toLowerCase());
    return k?[{name:v.name,value:v.validation[k],spec}]:[];
  });
  return choices.sort((a,b)=>(spec.direction==='min'?1:-1)*(a.value-b.value))[0]||null;
}
function defaultDirection(m){
  const name=m.toLowerCase().replace(/[ _-]/g,'').replace(/^(macro|micro|weighted)/,'');
  if(/^(mae|mse|rmse|mape|smape|loss|logloss|crossentropy|brier|error|perplexity)$/.test(name))return 'min';
  if(/^(r2|r²|accuracy|acc|auc|rocauc|auroc|f1|f1score|precision|recall|ap|map|rscore|pearson|spearman)$/.test(name))return 'max';
  return '';
}
function latestAttempt(runs){
  return runs.reduce((latest,r)=>(latest?.resumed_at||latest?.started||0)>(r.resumed_at||r.started||0)?latest:r,null);
}
function currentRun(){if(chosenRun==='new')return null;const rs=task?.runs||[];return rs.find(r=>r.id===chosenRun)||latestAttempt(rs);}
function samples(run){return run.versions||run.rounds;}
function stateLabel(r,v){
  if(v.test&&Object.keys(v.test).length)return 'Evaluated';
  if(v.state)return v.state;
  return r.status==='Completed'?'Not evaluated':r.status;
}
function metricLabel(key){
  const label=key.toUpperCase().replace(/[ _-]/g,'');
  return ['AUROC','ROCAUCSCORE'].includes(label)?'ROCAUC':label;
}
function chartMarkup(run,vs,metric,key,dir,width=760){
  const points=vs.map((v,i)=>({i,v,y:v.test?.[key]})).filter(p=>Number.isFinite(p.y));
  if(!points.length)return '<p class="plotEmpty">Waiting for results</p>';
  // Keep SVG coordinates in CSS pixels so a narrow screen doesn't flatten the plot.
  const W=width,H=Math.max(240,Math.min(320,Math.round(W*.44)));
  const L=W<480?73:88,R=20,T=24,B=28;
  let lo=Math.min(...points.map(p=>p.y)),hi=Math.max(...points.map(p=>p.y));
  const pad=(hi-lo)*.08||Math.abs(hi)*.08||1;lo-=pad;hi+=pad;
  const x=i=>vs.length===1?(L+W-R)/2:L+i*(W-L-R)/(vs.length-1);
  const y=n=>T+(hi-n)*(H-B-T)/(hi-lo);
  let grid='',dots='',step='',best=null,record=points[0];
  const spacing=(hi-lo)/4;
  const decimals=Math.max(0,1-Math.floor(Math.log10(spacing)));
  for(let j=0;j<=4;j++){
    const n=lo+spacing*j;
    const tick=decimals<=6 && Math.abs(n)<1e6 ? n.toFixed(decimals) : numberLabel(n);
    grid+='<path class="gridline" d="M'+L+' '+y(n)+'H'+(W-R)+'"/><text x="'+(L-9)+'" y="'+(y(n)+4)+'" text-anchor="end">'+escape(tick)+'</text>';
  }
  const intervals=Math.min(vs.length-1,10,Math.max(1,Math.floor((W-L-R)/42)));
  for(let j=0;j<=intervals;j++){
    const i=intervals?Math.round(j*(vs.length-1)/intervals):0;
    grid+='<text x="'+x(i)+'" y="'+(H-8)+'" text-anchor="middle">'+escape(vs[i].name)+'</text>';
  }
  for(const pt of points){
    const improved=best===null||(dir==='min'?pt.y<best:pt.y>best);
    if(dir){if(improved){best=pt.y;record=pt;}step+=(step?' H'+x(pt.i)+' V':'M'+x(pt.i)+' ')+y(best);}
    const label=pt.v.name+' · '+metric+' '+numberLabel(pt.y)+' · '+(run.analysis?.[pt.v.name]?.title||'View version')+' · '+duration(pt.v);
    dots+='<g role="button" tabindex="0" data-version="'+escape(pt.v.name)+'" aria-label="'+escape(label)+'"><title>'+escape(label)+'</title><circle cx="'+x(pt.i)+'" cy="'+y(pt.y)+'" r="11" fill="transparent"/><circle class="sample" cx="'+x(pt.i)+'" cy="'+y(pt.y)+'" r="'+(dir&&improved?5:3.8)+'"/></g>';
  }
  const bestX=x(record.i);
  const anchor=bestX<L+54?'start':bestX>W-R-54?'end':'middle';
  const label=dir?'<circle class="bestPoint" cx="'+bestX+'" cy="'+y(record.y)+'" r="5"/>'+
    '<text class="pointNote" x="'+bestX+'" y="'+Math.max(12,y(record.y)-12)+'" text-anchor="'+anchor+'">'+escape(record.v.name)+' · Best</text>':'';
  return '<svg viewBox="0 0 '+W+' '+H+'" aria-label="'+escape(metric)+' by version">'+grid+(dir?'<path class="bestLine" d="'+step+'"/>':'')+dots+label+'</svg>';
}
function metricTargets(run){
  const analysis=run.metric_analysis;
  if(analysis?.targets)return analysis.targets;
  // Older handoffs explicitly enumerate metric IDs. Preview only exact matches
  // while waiting for the remote analyst, never infer objectives from scores alone.
  const metricLine=run.brief?.match(/^[-*]?\s*Metrics?(?: \(recommended\))?:\s*([^\n]+)/im)?.[1];
  if(!metricLine)return [];
  const names=metricLine.split(/\s+(?:on|for|over)\s+/i)[0].split(/,\s*|\s+and\s+/i);
  const fields=analysis?.fields||[];
  if(!names.every(name=>fields.includes(name)))return [];
  return names.map(key=>({name:metricLabel(key),key}));
}
const chartResize=new ResizeObserver(entries=>{
  for(const {target} of entries){
    if(target.clientWidth && target.clientWidth!==target.chartWidth)target.drawChart?.();
  }
});
function metricBoard(board,run,vs,rows){
  const field=name=>board.querySelector('.'+name);
  field('versionTable').hidden=!rows.length;
  const analysis=run.metric_analysis;
  const targets=metricTargets(run);
  const selected=targets.find(t=>t.name===experimentView.metric)||targets[0];
  const name=selected?.name||'',key=selected?.key;
  experimentView.metric=name;
  const declared=Object.values(run.analysis||{}).map(a=>a.primary).find(p=>p&&metricLabel(p.name)===name);
  const dir=localStorage.getItem('direction:'+run.id+':'+name)??declared?.direction??(defaultDirection(name)||defaultDirection(key||''));
  markup(field('metricTabs'),targets.map(t=>'<button aria-pressed="'+(t===selected)+'" data-metric="'+escape(t.name)+'">'+escape(t.name)+'</button>').join(''));
  field('metricDirection').value=dir;
  field('metricDirection').hidden=!key;
  const measured=key?vs.filter(v=>Number.isFinite(v.test?.[key])):[];
  let best=null;
  if(dir)for(const v of measured){
    if(!best||(dir==='min'?v.test[key]<best.test[key]:v.test[key]>best.test[key]))best=v;
  }
  const lead=best?'<strong>'+escape(numberLabel(best.test[key]))+'</strong> <span>Best '+escape(name)+' · '+escape(best.name)+'</span>':'';
  markup(field('bestScore'),lead);
  let message='Waiting for the first evaluation';
  if(analysis&&analysis.state!=='ready')message='Identifying test metrics…';
  if(analysis?.state==='ready')message=selected?'No results yet for '+name:'No test metrics found in the task';
  field('retryTargets').hidden=!(analysis?.state==='ready'&&(!selected||!key));
  const chart=field('metricChart');
  // The caller appends later turns to vs. A resize must keep this turn's history.
  const history=vs.slice();
  chart.drawChart=()=>{
    chart.chartWidth=chart.clientWidth;
    markup(chart,measured.length?chartMarkup(run,history,name,key,dir,chart.chartWidth||760):'<p class="plotEmpty">'+escape(message)+'</p>');
  };
  if(chart.chartWidth===undefined)chartResize.observe(chart);
  chart.drawChart();
  field('plotLegend').hidden=!measured.length;
  field('plotLegend').lastElementChild.hidden=!dir;
  field('tableTest').textContent=name||'Test metrics';
  markup(field('versionRows'),rows.map(v=>{
    const a=run.analysis?.[v.name];
    const status=stateLabel(run,v);
    const title=a?.title||(status==='Evaluated'?'Preparing summary…':status);
    const score=key?v.test?.[key]:undefined;
    return '<tr class="'+(v===best?'bestVersion':'')+'" data-version="'+escape(v.name)+'"><td><button data-version="'+escape(v.name)+'">'+escape(v.name)+'</button></td><td>'+escape(title)+'</td><td>'+escape(numberLabel(score))+'</td><td>'+escape(duration(v))+'</td></tr>';
  }).join(''));
}
function openVersion(name){
  experimentView.detail=name;render();if(!$('versionDrawer').open)$('versionDrawer').showModal();
}
const artifactLists=new Map();
function artifactLinks(run,version){
  const url=endpoint(task.id,'artifacts/'+run.id+'/'+version), entry=artifactLists.get(url);
  if(!entry){
    artifactLists.set(url,{state:'pending'});
    api(url).then(files=>{artifactLists.set(url,{state:'ready',files});render();}).catch(()=>{
      artifactLists.set(url,{state:'failed'});render();
    });
  }
  if(entry?.state==='failed')return '<button data-reload-files>Reload file list</button>';
  if(entry?.state!=='ready')return '<p class="hint">Loading artifacts…</p>';
  return '<details><summary>Files ('+entry.files.length+')</summary><div class="artifactFiles">'+entry.files.map(n=>
    '<a href="'+url+'?file='+encodeURIComponent(n)+'">'+escape(n)+'</a>').join('')+'</div></details>';
}
function renderDrawer(run){
  const v=samples(run).find(v=>v.name===experimentView.detail);if(!v)return;
  const a=run.analysis?.[v.name]||{},done=Object.keys(v.test||{}).length>0;
  $('drawerTitle').textContent=v.name+' · '+(a.title||'Version details');
  let html='<div class="drawerFacts">'+escape(stateLabel(run,v))+' · Duration '+duration(v)+(run.parents?.[v.name]?' · Based on '+escape(run.parents[v.name]):'')+'</div>';
  if(Number.isFinite(v.estimated_start))html+='<p class="hint">The start time was not recorded. Duration is estimated from the first file written for this version to the evaluation results.</p>';
  const targets=metricTargets(run);
  for(const [s,label] of [['test','Test metrics'],['validation','Validation metrics']]){
    const values=Object.entries(v[s]||{}).map(([k,n])=>{
      const name=targets.find(t=>t.key===k)?.name||metricLabel(k);
      return '<span>'+escape(name)+' <b>'+escape(numberLabel(n))+'</b></span>';
    });
    if(values.length)html+='<h3>'+label+'</h3><div class="metricValues">'+values.join('')+'</div>';
  }
  const ref=run.parents?.[v.name]||run.rounds.filter(x=>Number(x.name.slice(1))<Number(v.name.slice(1))).at(-1)?.name;
  const other=run.rounds.find(x=>x.name===ref),name=experimentView.metric;
  const key=targets.find(t=>t.name===name)?.key;
  if(key&&Number.isFinite(other?.test?.[key])&&Number.isFinite(v.test?.[key])){
    const diff=v.test[key]-other.test[key];
    html+='<p class="hint">Change from '+escape(ref)+' in test '+escape(name)+' · '+(diff>0?'+':'')+escape(numberLabel(diff))+'</p>';
  }
  if(a.state==='ready'){for(const [k,label] of [['algorithm','Algorithm'],['change','Changes'],['interpretation','Interpretation']])html+='<h3>'+label+'</h3><div class="prose">'+prose(a[k])+'</div>';}
  else if(done){html+='<p class="hint">Preparing the version summary…</p>';}
  if(done){html+=artifactLinks(run,v.name)+'<div class="drawerActions"><a href="'+endpoint(task.id,'download/'+run.id+'/'+v.name)+'">Download artifacts ↓</a><button data-use-parent '+(task.active||!run.resumable?'disabled':'')+'>Reference this version</button></div>';}
  markup('drawerBody',html);
}
function experimentTurns(task,run,index){
  const messages=run.dialogue?.slice()||[];
  if(!messages.length){
    const reply=task.messages.experiment.filter(m=>m.role==='pi')[index];
    if(reply)messages.push(reply);
  }
  if(messages[0]?.role!=='user'){
    const launch=task.messages.experiment.filter(m=>m.role==='user')[index];
    messages.unshift(launch||{text:'Start experiment',role:'user'});
  }
  const turns=[];
  for(const message of messages){
    if(message.role==='user'){
      turns.push({message,job:message.job||run.id,versions:[],events:[],reply:''});
    }else{
      turns.at(-1).reply+=message.text||'';
    }
  }
  const byJob=new Map(turns.map(turn=>[turn.job,turn]));
  for(const v of samples(run)){
    const turn=byJob.get(run.origins?.[v.name])||turns[0];
    turn.versions.push(v);
  }
  for(const event of run.events||[]){
    const turn=byJob.get(event.job)||turns[0];
    turn.events.push(event);
  }
  return turns;
}

function experimentReply(text){
  // Older records include the launcher's workspace, GPU and per-round score lines.
  return text.replace(/^run=\/[^\n]*\n(?:gpu=[^\n]*\n)?/,'')
    .replace(/^\[v\d+\] test [^\n]*$/gm,'').trim();
}

function renderTurn(root,turn,run,history,live,queued){
  const user=root.querySelector('.me');
  const reference=user.querySelector('.versionRef');
  reference.hidden=!turn.message.parent;
  reference.textContent=turn.message.parent?'Reference · '+turn.message.parent:'';
  markup(user.querySelector('.userText'),userMessageBody(turn.message.text));
  const log=root.querySelector('.activity');
  log.hidden=!turn.events.length;
  log.querySelector('summary').textContent='Tool activity · '+turn.events.length;
  markup(log.querySelector('ol'),turn.events.slice().reverse().map(event=>
    '<li class="event"><time>'+escape(new Date(event.time).toLocaleTimeString('en-GB',{hourCycle:'h23'}))+
    '</time><div>'+escape(event.label)+' <code>'+escape(event.detail)+'</code></div><small>'+
    escape(event.state||(live?'Running':'Recorded'))+'</small></li>').join(''));
  const board=root.querySelector('.plotCard');
  board.hidden=!turn.versions.length&&!(live&&!queued&&turn.job===run.id);
  if(!board.hidden)metricBoard(board,run,history,turn.versions);
  const reply=root.querySelector('.answer');
  const text=experimentReply(turn.reply);
  reply.hidden=!text&&(!live||!board.hidden);
  reply.classList.toggle('working',live);
  markup(reply,queued?'Your experiment will start automatically when a GPU is available.':live?'Working…':prose(text));
}

const planRequests=new Set();
function renderRecovery(t,r,attempts,active){
  const recovery=r?.recovery;
  const restart=r?.status==='Failed'&&r===attempts.at(-1);
  $('retryExperimentBar').hidden=!restart&&!recovery;
  $('retryExperiment').hidden=!restart;
  $('retryExperiment').disabled=busy||!!active;
  const resume=$('resumeExperiment');
  resume.hidden=!recovery||!!recovery.lookup;
  resume.disabled=busy||!!active;
  if(!restart&&!recovery)return;
  const note=$('retryNote');
  const rounds=attempts[0].dialogue?.[0]?.rounds||attempts[0].count;
  $('retryExperiment').title='New attempt with the original task, data and '+rounds+' round'+(rounds===1?'':'s');
  if(recovery?.lookup){
    note.textContent='Checking the interrupted request…';
    if(!planRequests.has(recovery.job)){
      planRequests.add(recovery.job);
      api(endpoint(t.id,'experiment-plan'),{run:r.id}).then(refresh).catch(e=>{
        notify(e.message);
        setTimeout(()=>planRequests.delete(recovery.job),10000);
      });
    }
  }else if(recovery){
    const n=recovery.pending.length;
    note.textContent=n?r.rounds.length+(r.rounds.length===1?' round':' rounds')+' evaluated · '+n+' remaining through v'+recovery.last
      :'All requested rounds were evaluated. Only the report is missing.';
    resume.querySelector('span').textContent=n?'Resume from v'+recovery.pending[0]:'Finish report';
    resume.title=n?'Continue in this conversation and keep all evaluated rounds':'Use existing results without training';
  }else{
    note.textContent=rounds+(rounds===1?' round':' rounds')+' · Original task and data · Previous attempt saved';
  }
}

function renderExperimentBoard(t,runs,active){
  const r=currentRun(),key=(t?.id||'')+'/'+(r?.id||'new');
  const thread=$('experimentThread'),sc=$('expScroll');
  const changed=key!==experimentView.key;
  const follow=sc.scrollHeight-sc.clientHeight-sc.scrollTop<90;
  if(changed){
    Object.assign(experimentView,{key,metric:'',parent:'',detail:'',live:false});
    $('expMessage').value=localStorage.getItem('expdraft:'+key)||'';
    $('runBrief').open=false;
    thread.replaceChildren();
    sc.scrollTop=0;
    if($('versionDrawer').open)$('versionDrawer').close();
  }
  const live=active?.request.kind==='experiment'&&(active.request.run_id||active.id)===r?.id;
  const queued=live&&active.phase?.startsWith('Queued');
  const reconnect=live&&active.phase?.startsWith('Reconnecting');
  const running=live&&!queued&&!reconnect&&!active.stopping;
  setRunTimer(running?active.running_since:null);
  $('runSpinner').hidden=!live||queued;
  $('runSelect').disabled=busy;
  // Attempts share one experiment in the header, with separate journals and charts.
  const groups=new Map();
  for(const item of runs){
    const id=item.retry_root||item.id;
    if(!groups.has(id))groups.set(id,[]);
    groups.get(id).push(item);
  }
  const attempts=groups.get(r?.retry_root||r?.id)||[];
  const latest=latestAttempt(attempts);
  const archived=r&&r!==latest;
  const options=[...groups.values()].map((group,i)=>'<option value="'+escape(latestAttempt(group).id)+'">Experiment '+(i+1)+'</option>').reverse();
  if(!active||!r)options.push('<option value="new">New experiment</option>');
  markup('runSelect',options.join(''));
  $('runSelect').value=latest?.id||'new';
  $('attemptSelect').hidden=attempts.length<2;
  $('attemptSelect').disabled=busy;
  markup('attemptSelect',attempts.map((item,i)=>'<option value="'+escape(item.id)+'">Attempt '+(i+1)+' · '+escape(item.status)+'</option>').join(''));
  $('attemptSelect').value=r?.id||'';
  renderRecovery(t,r,attempts,active);
  $('runPanel').hidden=!r;
  $('expSetup').hidden=!!r;
  $('launchBar').hidden=!!r;
  $('liveStrip').hidden=!live;
  $('expComposer').hidden=!!active||!r?.resumable||!!archived&&!r?.recovery;
  $('expDock').hidden=!!r&&!live&&$('expComposer').hidden;
  $('runState').textContent='';
  if(!r)return;
  $('runBrief').hidden=!r.brief;
  markup('runBriefText',prose(r.brief));
  let state=(queued?'Queued':r.status)+' · '+r.rounds.length+(r.rounds.length===1?' round':' rounds')+' evaluated';
  if(!live&&Number.isFinite(r.elapsed_s))state+=' · '+elapsed(r.elapsed_s);
  const recommended=recommendation(r);
  if(recommended)state+=' · Recommended '+recommended.name+' (validation '+metricLabel(recommended.spec.name)+')';
  $('runState').dataset.state=queued?'Queued':r.status;
  $('runState').textContent=state;
  if(!live&&!r.versions&&!historyRequests.has(r.id)){
    historyRequests.add(r.id);
    api(endpoint(t.id,'history/'+r.id),{}).then(refresh).catch(e=>{historyRequests.delete(r.id);notify(e.message);});
  }
  const turns=experimentTurns(t,r,runs.indexOf(r));
  const added=thread.childElementCount<turns.length;
  const history=[];
  for(const [i,turn] of turns.entries()){
    let root=thread.children[i];
    if(!root){
      root=document.createElement('div');
      root.append($('experimentTurn').content.cloneNode(true));
      thread.append(root);
    }
    history.push(...turn.versions);
    const current=live&&i===turns.length-1;
    renderTurn(root,turn,r,history,current,current&&queued);
  }
  measureMessageFolds(thread);
  $('phase').textContent=live?(active.stopping?'Stopping… Waiting for confirmation from the compute server…':reconnect?'Reconnecting to the compute server…':phaseLabel(active)):'';
  $('stopExperiment').disabled=busy||!!active?.stopping;
  $('stopExperiment').title=queued?'Leave queue':'Stop experiment';
  $('stopExperiment').setAttribute('aria-label',$('stopExperiment').title);
  $('parentRef').hidden=!experimentView.parent;
  $('parentRef').textContent=(experimentView.parent||'')+' ×';
  $('expSend').disabled=busy||!!active||!$('expMessage').value.trim();
  if(experimentView.detail)renderDrawer(r);
  if(!changed&&experimentView.live&&!live&&follow){
    const answer=thread.lastElementChild.querySelector('.answer');
    sc.scrollTop+=answer.getBoundingClientRect().top-sc.getBoundingClientRect().top-52;
  }else if((live&&(changed||added))||(!changed&&follow)){
    sc.scrollTop=sc.scrollHeight;
  }
  experimentView.live=live;
}

document.addEventListener('DOMContentLoaded',()=>{
  $('attemptSelect').onchange=e=>{chosenRun=e.target.value;render();};
  $('resumeExperiment').onclick=()=>act(async()=>{
    const run=currentRun();
    task=await sendTurn('expModel','experiment-resume',{run:run.id,job:run.recovery.job});
    chosenRun=run.id;
  });
  $('retryExperiment').onclick=()=>act(async()=>{
    task=await sendTurn('expModel','experiment-retry',{run:currentRun().id});
    chosenRun=task.active.id;
  });
  $('experimentThread').onclick=e=>{
    const toggle=e.target.closest('.foldToggle');
    if(toggle){toggleMessage(toggle);return;}
    const target=e.target.closest('[data-version],[data-metric],.retryTargets');
    if(!target)return;
    if(target.dataset.version)openVersion(target.dataset.version);
    else if(target.dataset.metric){experimentView.metric=target.dataset.metric;render();}
    else act(async()=>{task=await api(endpoint(task.id,'analyze'),{run:currentRun().id,targets:true});});
  };
  $('experimentThread').onchange=e=>{
    if(!e.target.matches('.metricDirection'))return;
    localStorage.setItem('direction:'+currentRun().id+':'+experimentView.metric,e.target.value);
    render();
  };
  $('experimentThread').onkeydown=e=>{
    const point=e.target.closest('.metricChart [data-version]');
    if(point&&['Enter',' '].includes(e.key)){e.preventDefault();openVersion(point.dataset.version);}
  };
  $('expMessage').onkeydown=e=>{
    if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!$('expSend').disabled){e.preventDefault();$('expSend').click();}
  };
  const drawer=$('versionDrawer');
  $('drawerClose').onclick=()=>drawer.close();
  drawer.onclose=()=>{experimentView.detail='';};
  if(!('closedBy' in drawer)){
    // The backdrop and the drawer's own padding both target the dialog.
    const outside=e=>{
      const rect=drawer.getBoundingClientRect();
      return e.target===drawer && (e.clientX<rect.left || e.clientX>=rect.right ||
        e.clientY<rect.top || e.clientY>=rect.bottom);
    };
    let startedOutside=false;
    drawer.onpointerdown=e=>{startedOutside=outside(e);};
    drawer.onclick=e=>{if(startedOutside && outside(e))drawer.close();};
  }
  $('drawerBody').onclick=e=>{
    const name=experimentView.detail;
    if(e.target.closest('[data-use-parent]')){experimentView.parent=name;$('versionDrawer').close();render();$('expMessage').focus();}
    if(e.target.closest('[data-reload-files]')){artifactLists.delete(endpoint(task.id,'artifacts/'+currentRun().id+'/'+name));render();}
  };
  $('stopExperiment').onclick=()=>act(async()=>{task=await api(endpoint(task.id,'experiment-stop'),{job:task.active.id});});
  $('newProtocol').onclick=()=>{
    changeStage('data');
    $('message').focus();
  };
  $('parentRef').onclick=()=>{experimentView.parent='';render();};
  $('expMessage').oninput=()=>{localStorage.setItem('expdraft:'+experimentView.key,$('expMessage').value);$('expSend').disabled=busy||!$('expMessage').value.trim();};
  $('expSend').onclick=()=>act(async()=>{
    task=await sendTurn('expModel','experiment-turn',{run:currentRun().id,text:$('expMessage').value.trim(),
      parent:experimentView.parent||null});
    $('expMessage').value='';localStorage.removeItem('expdraft:'+experimentView.key);experimentView.parent='';
  });
});
