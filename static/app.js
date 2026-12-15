const $ = id => document.getElementById(id);
const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const endpoint = (id, action='') => '/api/tasks/'+id+(action?'/'+action:'');
let rows=[], task=null, stage='data', serial=0, busy=false, timer, chatKey='', chosenRun='';
let menuId=null, dialogId=null, editing=null;
const hiddenSessions=new Set();
const queues=new Map(), timers=new Map(), historyRequests=new Set();
function queued(){const id=task?.id||'';if(!queues.has(id))queues.set(id,[]);return queues.get(id);}
function notify(s){$('notice').textContent=s;clearTimeout(timer);timer=setTimeout(()=>$('notice').textContent='',5500);}
async function api(url, body){
  const res=await fetch(url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  if(!res.ok){const err=await res.json().catch(()=>({}));throw Error(err.error||'Request failed ('+res.status+')');}
  return res.json();
}
function markup(target,html){
  const element=typeof target==='string'?$(target):target;
  if(element._html!==html){element.innerHTML=html;element._html=html;}
}
function readLocal(key){
  try{return JSON.parse(localStorage.getItem(key));}catch{return null;}
}
let catalog=readLocal('piCatalog'),catalogError=false,loadingModels=false,modelFetchTime=0;
function modelKey(id){
  const scope=id==='expModel'?currentRun()?.id:id;
  return 'pendingModel:'+(task?.id||'new')+':'+scope;
}
async function sendTurn(id,action,body){
  const key=modelKey(id),model=readLocal(key);
  if(model)body.model=model;
  const result=action==='edit'?await submitEdit(body):await api(endpoint(task.id,action),body);
  if(model&&localStorage.getItem(key)===JSON.stringify(model))localStorage.removeItem(key);
  return result;
}
const sessionModels=new Map();
function recordedModel(kind,session){
  const key=[task.id,kind,session].join('/');
  if(!sessionModels.has(key)&&!task.active){
    sessionModels.set(key,null);
    api(endpoint(task.id,'session-model'),{stage:kind,run:session,session}).then(result=>{
      sessionModels.set(key,result.model?.id?result.model:null);paintModels();
    }).catch(()=>{setTimeout(()=>sessionModels.delete(key),60000);});
  }
  return sessionModels.get(key);
}
async function loadModels(){
  if(loadingModels||Date.now()-modelFetchTime<(catalogError?15000:60000))return;
  loadingModels=true;
  try{
    catalog=await api('/api/models');
    localStorage.setItem('piCatalog',JSON.stringify(catalog));
    catalogError=false;
  }
  catch{catalogError=true;}
  finally{loadingModels=false;modelFetchTime=Date.now();paintModels();}
}
function paintModels(){
  const run=currentRun();
  let dataModel=readLocal(modelKey('dataModel'))||task?.models?.data;
  let expModel=readLocal(modelKey('expModel'))||run?.model;
  if(!dataModel&&stage==='data'&&task?.messages.data.length)
    dataModel=recordedModel('data',task.rpc_session||task.branch||'main');
  if(!expModel&&stage==='experiment'&&run?.resumable)
    expModel=recordedModel('experiment',run.id);
  for(const [id,chosen,existing] of [
    ['dataModel',dataModel,task?.messages.data.length],
    ['launchModel',readLocal(modelKey('launchModel'))||task?.models?.experiment,false],
    ['expModel',expModel,!!run]
  ]){
    const list=catalog?.models||[],model=chosen||(!existing&&catalog?.default);
    const index=model?list.findIndex(m=>m.id===model.id&&m.provider===model.provider):-1;
    const label=model?model.id+(catalog?' (unavailable)':''):!catalog?(catalogError?'Models unavailable':'Default model'):!list.length?'No models available':'Current model';
    const options=list.map((m,i)=>'<option value="'+i+'">'+escape(m.id)+(list.some(o=>o!==m&&o.id===m.id)?' · '+escape(m.provider):'')+'</option>');
    if(index<0)options.unshift('<option value="" disabled>'+escape(label)+'</option>');
    markup(id,options.join(''));$(id).value=index<0?'':String(index);
    $(id).disabled=busy||!!task?.active||!list.length;
    $(id).title='Choose the pi model for your next message';
  }
}
for(const id of ['dataModel','launchModel','expModel']){
  $(id).onchange=()=>{
    const model=catalog?.models[Number($(id).value)];
    if(model)localStorage.setItem(modelKey(id),JSON.stringify(model));
  };
}
function icon(name){
  return '<svg class="icon" aria-hidden="true"><use href="/icons.svg#'+name+'"/></svg>';
}
function sidebar(){
  markup('sessions',rows.filter(r=>!hiddenSessions.has(r.id)).map(r=>{
    const active=r.id===task?.id?task.active:r.active;
    const open='<button class="session '+(active?'running':'')+'" aria-current="'+(r.id===task?.id)+'" data-id="'+r.id+'" '+(busy?'disabled':'')+' title="'+escape(r.title)+'">'+icon('chat')+'<span>'+escape(r.title)+'</span></button>';
    const mark=r.deleting?'Deleting':r.pinned?'<span aria-label="Pinned" title="Pinned">'+icon('pin')+'</span>':'';
    return '<div class="sessionRow">'+open+'<small class="pinned">'+mark+'</small><button class="more" data-more="'+r.id+'" aria-label="'+escape(r.title)+' actions" aria-controls="sessionMenu" aria-expanded="'+(r.id===menuId)+'" '+(busy?'disabled':'')+'>'+icon('more')+'</button></div>';
  }).join(''));
  if(menuId&&!rows.some(r=>r.id===menuId))closeMenu();
  $('new').disabled=busy;
}
function prewarm(){
  if(stage==='data' && task && !task.deleting)
    api(endpoint(task.id,'warm'),{}).catch(()=>{}); // Sending also reconnects on demand.
}
function assign(t,view){
  editing=null;
  task=t;
  stage=view?.stage||localStorage.getItem('stage:'+t.id)||'data';
  $('message').value=localStorage.getItem('draft:'+t.id)??t.draft;
  $('rounds').value=localStorage.getItem('rounds:'+t.id)||'3';
  chosenRun=view?.run||'';chatKey='';
  document.body.classList.remove('navopen');render();prewarm();
}
async function select(id){if(busy)return;const version=++serial;const t=await api(endpoint(id));if(version===serial)assign(t);}
function changeStage(s){
  stage=s;if(task)localStorage.setItem('stage:'+task.id,s);render();prewarm();
}
function rememberView(){
  // History entries survive reloads but are not shared across visits or tabs.
  const saved=history.state?.dsagent;
  if(!task){
    if(saved)history.replaceState(null,'');
    return;
  }
  const run=chosenRun || (stage==='experiment' ? currentRun()?.id : '') || '';
  if(saved?.id!==task.id || saved.stage!==stage || saved.run!==run)
    history.replaceState({dsagent:{id:task.id,stage,run}},'');
}
function render(){
  rememberView();
  sidebar();const data=stage==='data';
  paintModels();loadModels();
  $('dataPanel').hidden=!data;$('expPanel').hidden=data;
  $('dataTab').setAttribute('aria-pressed',data);$('expTab').setAttribute('aria-pressed',!data);
  const showRuns=!data && !!task?.runs?.length;
  const transferFocus=showRuns && document.activeElement===$('expTab');
  $('expTab').hidden=showRuns;
  $('runSelect').hidden=!showRuns;
  $('heading').textContent=$('heading').title=task?.title||'New task';
  if(data){setRunTimer(null);renderChat();}else renderExperiment();
  if(transferFocus)$('runSelect').focus();
}
function phaseLabel(active){
  return active.phase || 'Working…';
}
const fileStyles = [
  {kind:'table', extensions:'csv tsv xls xlsx ods parquet feather arrow', mark:'▦'},
  {kind:'structured', extensions:'json jsonl ndjson xml yaml yml', mark:'{}'},
  {kind:'array', extensions:'npy npz h5 hdf5 mat pt pth pkl pickle', mark:'[ ]'},
  {kind:'archive', extensions:'zip gz bz2 xz tar tgz 7z rar', mark:'Zip'},
  {kind:'image', extensions:'png jpg jpeg webp gif tif tiff bmp svg', mark:'◩'},
  {kind:'document', extensions:'pdf md txt rtf doc docx', mark:'Aa'},
  {kind:'code', extensions:'py r sql ipynb js sh', mark:'</>'}
].map(style=>({...style, extensions:new Set(style.extensions.split(' '))}));
function fileSize(bytes){
  if(!Number.isFinite(bytes))return '';
  const units=['B','KB','MB','GB','TB'];
  let amount=bytes, unit=0;
  while(amount>=1000 && unit<units.length-1){amount/=1000;unit++;}
  return Number(amount.toFixed(amount<10?1:0))+' '+units[unit];
}
function fileCard(name,{size,status,controls=''}={}){
  const ext=name.match(/\.([a-z0-9]+)$/i)?.[1].toLowerCase()||'';
  const style=fileStyles.find(s=>s.extensions.has(ext));
  const label=[ext.toUpperCase()||'File',status||fileSize(size)].filter(Boolean).join(' · ');
  return '<span class="fileCard" data-kind="'+(style?.kind||'other')+'">'+
    '<span class="fileMark" aria-hidden="true">'+escape(style?.mark||'•')+'</span>'+
    '<span class="fileInfo"><span class="fileName" title="'+escape(name)+'">'+escape(name)+'</span>'+
    '<small>'+escape(label)+'</small></span>'+controls+'</span>';
}
function fileOperations(){
  const ops=new Map(Object.entries(task?.file_changes||{}).map(([name,state])=>[name,{name,state}]));
  for(const item of queued())ops.set(item.name,item);
  return ops;
}
function composerFiles(files,messages){
  const mentioned=new Set(messages.flatMap(m=>m.files||[]));
  return files.filter(f=>f.pending||!mentioned.has(f.name));
}
function attachment(name,op,size){
  const safe=escape(name);
  if(op?.state==='upload'){
    const ack=task?.upload_progress?.[name];
    const percent=Math.floor(Math.min(100,op.percent ?? (ack?.total ? ack.received*100/ack.total : 0)));
    return fileCard(name,{status:'Uploading '+percent+'%',controls:'<span class="transferRing" style="--portion:'+percent+
      '%" role="progressbar" aria-label="Uploading '+safe+'" aria-valuenow="'+percent+'"></span>'});
  }
  const failed=op?.state==='failed';
  const disabled=busy||task?.active?' disabled':'';
  const retry=failed?'<button class="fileRetry" data-retry="'+safe+'" aria-label="Retry uploading '+safe+'"'+disabled+'>Retry</button>':'';
  const remove='<button class="fileX" data-remove="'+safe+'" aria-label="Remove '+safe+'" title="Remove attachment"'+disabled+'>×</button>';
  return fileCard(name,{size,status:failed?'Upload failed':'',controls:retry+remove});
}
function userMessageBody(text=''){
  return '<div class="messageFold"><div class="messagePreview prose">'+prose(text)+'</div>'+
    '<button type="button" class="foldToggle" aria-expanded="false" hidden>Show more</button></div>';
}
function setMessageExpanded(fold,expanded){
  fold.toggleAttribute('data-expanded',expanded);
  const button=fold.querySelector('.foldToggle');
  button.setAttribute('aria-expanded',String(expanded));
  button.textContent=expanded?'Show less':'Show more';
}
function measureMessageFolds(root){
  for(const fold of root.querySelectorAll('.messageFold')){
    const preview=fold.firstElementChild, button=fold.lastElementChild;
    if(!preview.clientWidth)continue;
    // Compare against the same 20-line limit even when the full text is open.
    const limit=parseFloat(getComputedStyle(preview).lineHeight)*20;
    const overflows=fold.hasAttribute('data-expanded') ? preview.scrollHeight>limit+1 : preview.scrollHeight>preview.clientHeight+1;
    if(!overflows && fold.hasAttribute('data-expanded'))setMessageExpanded(fold,false);
    button.hidden=!overflows;
  }
}
function toggleMessage(button){
  const fold=button.closest('.messageFold');
  setMessageExpanded(fold,!fold.hasAttribute('data-expanded'));
}
function messageCard(m,index,locked){
  const user=m.role==='user', editingHere=editing?.id===m.id;
  const options=task.versions?.[index]||[], position=options.indexOf(task.branch);
  const disabled=locked?' disabled':'';
  const button=(action,label,symbol,extra='')=>'<button type="button" data-action="'+action+'" '+extra+
    ' aria-label="'+label+'" title="'+label+'"'+disabled+'>'+symbol+'</button>';
  let controls='';
  if(options.length>1){
    controls+=button('version','Previous version','‹',position>0?'data-target="'+options[position-1]+'"':'disabled');
    controls+='<small>'+ (position+1)+' / '+options.length+'</small>';
    controls+=button('version','Next version','›',position<options.length-1?'data-target="'+options[position+1]+'"':'disabled');
  }
  controls+=user?button('edit','Edit message',icon('edit')):button('retry','Regenerate response',icon('retry'));
  const files=m.files?.length?'<span class="sentFiles">'+m.files.map(name=>
    fileCard(name,{size:task.files.find(f=>f.name===name)?.size})).join('')+'</span>':'';
  const content=editingHere
    ? '<div class="inlineEdit"><div class="editAttachments">'+editing.attachments.map((a,i)=>
      fileCard(a.name,{size:a.file?.size??task.files.find(f=>f.name===a.name)?.size,status:a.missing?'File removed':'',
        controls:'<button type="button" class="fileX" data-action="detach" data-index="'+i+
        '" aria-label="Remove '+escape(a.name)+'"'+disabled+'>×</button>'})).join('')+'</div><textarea aria-label="Edit sent message">'+escape(editing.text)+'</textarea><div>'+
      '<input type="file" multiple hidden class="editPicker">'+button('attach-edit','Attach files',icon('attach')+'Add files')+button('discard','Cancel editing','Cancel')+button('resend','Send edited message',busy?'Sending…':'Resend')+'</div></div>'
    : (user?'<div class="bubble" data-action="edit" title="Click to edit message">':'<div class="prose">')+files+(user?userMessageBody(m.text):prose(m.text))+'</div>'+
      '<div class="messageActions">'+controls+'</div>';
  return '<article data-msg="'+escape(m.id)+'" class="msg '+(user?'me':'assistant')+'" aria-label="'+
    (user?'Your message':'Data agent reply')+'">'+content+'</article>';
}

function renderChat(){
  const messages=task?.messages.data||[], active=task?.active;
  const empty=!messages.length;
  $('welcome').hidden=!empty;$('dataPanel').classList.toggle('empty',empty);
  const ops=fileOperations();
  const visible=name=>ops.get(name)?.state!=='delete';
  const files=(task?.files||[]).filter(f=>visible(f.name));
  $('attach').disabled=busy||!!active;$('send').disabled=busy||!!active||ops.size>0||!$('message').value.trim();
  const generating=active?.request.kind==='data';
  $('send').hidden=generating;
  $('stop').hidden=!generating;
  $('stop').disabled=busy||!!active?.stopping;
  const inComposer=composerFiles(files,messages);
  const pending=new Set([...inComposer.map(f=>f.name),...[...ops.keys()].filter(visible)]);
  markup('pending',[...pending].map(name=>attachment(name,ops.get(name),files.find(f=>f.name===name)?.size)).join(''));
  fitDataMessage();
  const phase=generating?(active.stopping?'Stopping…':phaseLabel(active)):'';
  const key=JSON.stringify([task?.id,messages,files.map(f=>[f.name,f.size]),phase,task?.versions,editing?.id,editing?.attachments.map(a=>[a.name,!!a.file]),!!active,busy,ops.size]);
  if(key===chatKey)return;
  const sc=$('scroll'),follow=!chatKey||sc.scrollHeight-sc.scrollTop-sc.clientHeight<90;
  const stream=$('stream');
  const scope=JSON.stringify([task?.id,task?.branch]);
  const opened=new Set(stream.dataset.scope===scope ? [...stream.querySelectorAll('.messageFold[data-expanded]')].map(el=>el.closest('[data-msg]').dataset.msg) : []);
  markup('stream',messages.map((m,i)=>messageCard(m,i,busy||!!active||!!ops.size)).join('')+(phase?'<p class="status" role="status">'+escape(phase)+'</p>':''));
  stream.dataset.scope=scope;
  if(opened.size){
    for(const fold of stream.querySelectorAll('.messageFold')){
      if(opened.has(fold.closest('[data-msg]').dataset.msg))setMessageExpanded(fold,true);
    }
  }
  measureMessageFolds(stream);
  if(follow)sc.scrollTop=sc.scrollHeight;chatKey=key;
}
// A viewport or stage change can rewrap existing text without changing the messages.
const foldWidths=new WeakMap();
const foldResize=new ResizeObserver(entries=>{
  for(const {target,contentRect} of entries){
    if(foldWidths.get(target)===contentRect.width)continue;
    foldWidths.set(target,contentRect.width);
    if(contentRect.width)measureMessageFolds(target);
  }
});
for(const id of ['stream','experimentThread'])foldResize.observe($(id));
const confirming=new Set();
async function confirmOnEntry(t,retry=false){
  if(confirming.has(t.id))return;
  confirming.add(t.id);
  try{
    const body=t.brief_revision?{revision:t.brief_revision}:{brief:t.brief};
    const result=await api(endpoint(t.id,'confirm'),{...body,retry});
    if(task?.id===t.id && task.ready && task.brief_revision===t.brief_revision){
      task.summary={...task.summary,accepted:true};
      task.final_brief=result.final_brief;
      render();
    }
  }catch(e){notify(e.message);}
  finally{confirming.delete(t.id);}
}
function renderExperiment(){
  const runs=task?.runs||[],active=task?.active;
  const legacy=task?.ready && !task?.intake?.evaluation && task?.brief;
  const ready=task?.ready && task?.intake?.evaluation && task.files.length;
  const summary=task?.summary;
  const failed=summary?.state==='failed';
  const prepared=summary?.state==='ready' && summary.accepted && task.final_brief;
  if(ready && !summary?.accepted && !failed && !busy)confirmOnEntry(task);
  $('launch').textContent=legacy?'Review summary':failed?'Retry task summary':'Start experiment';
  $('launch').disabled=(!legacy && !(ready && (prepared || failed)))||!!active||busy;$('rounds').disabled=!!active||busy;
  $('gate').textContent=active?phaseLabel(active):legacy?'Review the existing summary first.':ready?(failed?'Could not prepare the task description. '+summary.error:prepared?'':'Preparing the final task description…'):(task?.blockers?.join('. ')||'Go to Data to upload files and describe your task.');
  $('gate').hidden=!$('gate').textContent;
  const preview=prepared||task?.brief||'';
  $('snapshot').hidden=!preview;markup('snapshot',prose(preview));
  renderExperimentBoard(task,runs,active);

}
function clearClientState(id){
  for(const key of Object.keys(localStorage)){
    if(key.startsWith('pendingModel:'+id+':'))localStorage.removeItem(key);
  }
  for(const prefix of ['draft:','stage:','rounds:'])localStorage.removeItem(prefix+id);
  clearTimeout(timers.get(id));timers.delete(id);queues.delete(id);
}
function showEmpty(){
  localStorage.removeItem('current');task=null;stage='data';chosenRun='';chatKey='';
  $('message').value='';$('rounds').value='3';render();
}
async function refresh(){
  const version=serial,id=task?.id;if(busy)return;
  const list=await api('/api/tasks');
  if(serial!==version||busy)return;
  for(const key of Object.keys(localStorage)){
    const match=/^(?:draft|stage|rounds):([a-f0-9]{32})$/.exec(key);
    if(match&&!hiddenSessions.has(match[1])&&!list.some(r=>r.id===match[1]))clearClientState(match[1]);
  }
  rows=list.filter(r=>!hiddenSessions.has(r.id));
  if(id&&!rows.some(r=>r.id===id)){
    clearClientState(id);
    if(rows.length)await select(rows[0].id);else showEmpty();
    return;
  }
  const saved=!id && history.state?.dsagent;
  if(saved){
    if(!rows.some(row=>row.id===saved.id)){showEmpty();return;}
    const restored=await api(endpoint(saved.id));
    if(serial===version&&!busy)assign(restored,saved);
    return;
  }
  const t=id?await api(endpoint(id)):null;
  if(serial!==version||busy)return;
  if(t)task=t;render();
}
async function act(fn){
  if(busy)return;busy=true;++serial;render();
  try{await fn();}catch(e){notify(e.message);}
  finally{busy=false;$('uploading').textContent='';render();refresh().catch(e=>notify(e.message));}
}
function paintFiles(id){
  if(task?.id===id && stage==='data')renderChat();
}
const progressWatchers=new Set();
async function watchUploads(id){
  if(progressWatchers.has(id))return;
  progressWatchers.add(id);
  try{
    while((queues.get(id)||[]).some(item=>item.state==='upload')){
      try{
        const changes=await api(endpoint(id,'upload-progress'));
        for(const item of queues.get(id)||[]){
          const ack=changes[item.name];
          if(item.state==='upload' && ack?.total){
            item.percent=Math.max(item.percent,100*ack.received/ack.total);
          }
        }
        paintFiles(id);
      }catch{/* Keep the last acknowledged value during a temporary polling failure. */}
      await new Promise(resolve=>setTimeout(resolve,250));
    }
  }finally{progressWatchers.delete(id);}
}
function upload(id,item){
  item.state='upload';item.percent=0;
  paintFiles(id);
  const req=new XMLHttpRequest();
  req.open('POST',endpoint(id,'upload')+'?name='+encodeURIComponent(item.name));
  function failed(message){
    item.state='failed';
    if(task?.id===id)notify(item.name+' — '+message);
    paintFiles(id);
  }
  req.onerror=()=>failed('Connection lost. Try again.');
  req.onload=()=>{
    let data={};
    try{data=JSON.parse(req.responseText);}catch{}
    if(req.status!==200||!data.file){failed(data.error||'Upload failed');return;}
    const q=queues.get(id)||[];
    queues.set(id,q.filter(x=>x!==item));
    if(task?.id===id){
      ++serial;
      if(!task.files.some(f=>f.id===data.file.id))task.files.push(data.file);
      if(task.file_changes)delete task.file_changes[item.name];
      task.ready=false;task.final_brief=null;
      task.blockers=['Files have changed. Review them in Data.'];
      render();
    }
  };
  req.send(item.file);
  watchUploads(id);
}
function startFiles(files){
  const q=queued(),id=task.id;
  for(const file of files){
    if(q.some(x=>x.name===file.name)||task.files.some(x=>x.name===file.name)||task.file_changes?.[file.name]){
      notify('A file with this name has already been added. '+file.name);continue;
    }
    const item={name:file.name,file};
    q.push(item);upload(id,item);
  }
}
function addFiles(files){
  if(busy||task?.active||!files.length)return;
  if(task){startFiles(files);return;}
  act(async()=>{
    const t=await create();
    localStorage.setItem('draft:'+t.id,$('message').value);
    assign(t);startFiles(files);
  });
}
async function removeAttachment(name){
  if(!task||busy||task.active)return;
  const id=task.id,q=queued(),item=q.find(x=>x.name===name);
  if(item?.state==='failed'){queues.set(id,q.filter(x=>x!==item));renderChat();return;}
  const file=task.files.find(f=>f.name===name);
  if(!file||fileOperations().has(name))return;
  const op={name,state:'delete'};q.push(op);paintFiles(id);
  try{
    const query=new URLSearchParams({name,id:file.id||''});
    const res=await fetch(endpoint(id,'file')+'?'+query,{method:'DELETE'});
    if(!res.ok)throw Error((await res.json()).error||'Delete failed');
    if(task?.id===id){
      task.files=task.files.filter(f=>f.name!==name || f.id!==file.id);
      task.ready=false;task.final_brief=null;
      task.blockers=['Files have changed. Review them in Data.'];
    }
  }catch(e){notify(name+' could not be deleted. '+e.message);}
  finally{
    queues.set(id,(queues.get(id)||[]).filter(x=>x!==op));
    if(task?.id===id){
      ++serial;
      if(task.file_changes)delete task.file_changes[name];
      render();
      refresh().catch(e=>notify(e.message));
    }
  }
}
async function create(){
  const t=await api('/api/tasks',{title:'New task'});
  if(!task){
    for(const id of ['dataModel','launchModel']){
      const key=modelKey(id),value=localStorage.getItem(key);
      if(value)localStorage.setItem('pendingModel:'+t.id+':'+id,value);
      localStorage.removeItem(key);
    }
  }
  rows.unshift(t);return t;
}
async function send(){
  const text=$('message').value.trim();
  if(!text||task?.active||fileOperations().size)return;
  if(!task){
    const t=await create();localStorage.setItem('draft:'+t.id,$('message').value);assign(t);
  }
  const id=task.id;clearTimeout(timers.get(id));
  $('uploading').textContent='Sending…';
  task=await sendTurn('dataModel','data',{text,files:composerFiles(task.files,task.messages.data).map(f=>f.name)});
  const row=rows.find(r=>r.id===id);if(row)row.title=task.title;
  if($('message').value.trim()===text){$('message').value='';localStorage.removeItem('draft:'+id);}
}
$('new').onclick=()=>act(async()=>{assign(await create());$('message').focus();});
function closeMenu(restoreFocus=false){
  const trigger=document.querySelector('[data-more="'+menuId+'"]');
  $('sessionMenu').hidden=true;menuId=null;
  trigger?.setAttribute('aria-expanded','false');
  if(restoreFocus)trigger?.focus();
}
function openMenu(button){
  const id=button.dataset.more, row=rows.find(r=>r.id===id);
  if(menuId===id){closeMenu(true);return;}
  closeMenu();menuId=id;
  const menu=$('sessionMenu'), rect=button.getBoundingClientRect();
  $('pinAction').querySelector('span').textContent=row.pinned?'Unpin':'Pin';
  $('pinAction').disabled=$('renameAction').disabled=!!row.deleting;
  $('deleteAction').disabled=!!row.active;
  $('deleteAction').title=row.active?'Wait for the current run to finish before deleting this task':'';
  $('deleteAction').querySelector('span').textContent=row.deleting?'Retry deletion':'Delete';
  menu.hidden=false;
  menu.style.left=Math.max(5,rect.right-menu.offsetWidth)+'px';
  menu.style.top=(rect.bottom+menu.offsetHeight+6<innerHeight?rect.bottom+3:Math.max(4,rect.top-menu.offsetHeight-3))+'px';
  button.setAttribute('aria-expanded','true');menu.querySelector('button:not(:disabled)')?.focus();
}
$('sessions').onclick=e=>{
  const more=e.target.closest('[data-more]');
  if(more){openMenu(more);return;}
  const b=e.target.closest('[data-id]');
  if(b){closeMenu();select(b.dataset.id).catch(e=>notify(e.message));}
};
document.addEventListener('pointerdown',e=>{if(menuId&&!e.target.closest('#sessionMenu,[data-more]'))closeMenu();});
document.addEventListener('keydown',e=>{if(menuId&&e.key==='Escape')closeMenu(true);});
$('sessions').addEventListener('scroll',()=>closeMenu());window.addEventListener('resize',()=>closeMenu());
$('renameAction').onclick=()=>{
  dialogId=menuId;closeMenu();
  $('renameInput').value=rows.find(r=>r.id===dialogId).title;
  $('renameDialog').showModal();$('renameInput').select();
};
$('cancelRename').onclick=()=>$('renameDialog').close();
$('renameForm').onsubmit=e=>{
  e.preventDefault();const title=$('renameInput').value.trim();
  if(!title){$('renameInput').focus();return;}
  const id=dialogId;
  act(async()=>{
    const t=await api(endpoint(id,'rename'),{title});
    if(task?.id===id)task=t;
    const row=rows.find(r=>r.id===id);if(row)row.title=t.title;
    $('renameDialog').close();
  });
};
$('pinAction').onclick=()=>{
  const id=menuId,pinned=!rows.find(r=>r.id===id).pinned;closeMenu();
  act(async()=>{
    const t=await api(endpoint(id,'pin'),{pinned});
    if(task?.id===id)task=t;
    rows=await api('/api/tasks');
  });
};
$('deleteAction').onclick=()=>{
  dialogId=menuId;closeMenu();
  $('deleteName').textContent=rows.find(r=>r.id===dialogId).title;$('deleteDialog').showModal();
};
$('confirmDelete').onclick=async()=>{
  const id=dialogId;
  $('deleteDialog').close();
  if(busy||hiddenSessions.has(id))return;
  const oldIndex=rows.findIndex(row=>row.id===id), oldRow=rows[oldIndex];
  ++serial;
  hiddenSessions.add(id);
  rows=rows.filter(row=>row.id!==id);
  if(task?.id===id){
    showEmpty();
    if(rows.length)select(rows[0].id).catch(e=>notify(e.message));
  }else{
    sidebar();
  }
  try{
    const response=await fetch(endpoint(id,'purge'),{method:'DELETE'});
    if(!response.ok)throw Error((await response.json()).error||'Delete failed');
    clearClientState(id);
    notify('Task removed. Files will be deleted in the background.');
  }catch(e){
    hiddenSessions.delete(id);
    if(oldRow&&!rows.some(row=>row.id===id))rows.splice(oldIndex,0,oldRow);
    sidebar();
    notify('Could not confirm deletion. '+e.message);
  }finally{
    refresh().catch(()=>{});
  }
};
const narrowScreen=matchMedia('(max-width: 720px)');
function toggleSidebar(open){
  closeMenu();
  if(narrowScreen.matches)document.body.classList.toggle('navopen',open);
  else document.body.classList.toggle('collapsed',!open);
  $(open?'closeNav':'openNav').focus();
}
$('openNav').onclick=()=>toggleSidebar(true);
$('closeNav').onclick=$('shade').onclick=()=>toggleSidebar(false);
narrowScreen.onchange=()=>document.body.classList.remove('navopen');
document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && document.body.classList.contains('navopen') && !document.querySelector('dialog[open]') && !menuId)toggleSidebar(false);
},true);
$('dataTab').onclick=()=>changeStage('data');$('expTab').onclick=()=>changeStage('experiment');
$('runSelect').onchange=e=>{chosenRun=e.target.value;render();};
$('rounds').innerHTML=Array.from({length:100},(_,i)=>'<option>'+(i+1)+'</option>').join('');$('rounds').value='3';
$('rounds').onchange=()=>{if(task)localStorage.setItem('rounds:'+task.id,$('rounds').value);};
$('launch').onclick=()=>act(async()=>{if(task.summary?.state==='failed'){await confirmOnEntry(task,true);return;}if(task.ready && !task.intake?.evaluation){task=await sendTurn('dataModel','recheck',{});changeStage('data');return;}
  task=await sendTurn('launchModel','experiment',{rounds:Number($('rounds').value),...(task.brief_revision?{revision:task.brief_revision}:{final_brief:task.final_brief})});chosenRun='';});
$('attach').onclick=()=>$('files').click();
$('files').onchange=e=>{addFiles([...e.target.files]);e.target.value='';};
$('pending').onclick=e=>{
  const b=e.target.closest('button');if(!b||busy||task?.active)return;
  if(b.dataset.remove!==undefined)removeAttachment(b.dataset.remove);
  if(b.dataset.retry!==undefined){
    const item=queued().find(x=>x.name===b.dataset.retry && x.state==='failed');
    if(item)upload(task.id,item);
  }
};
$('compose').ondragover=e=>{e.preventDefault();$('compose').classList.add('over');};
$('compose').ondragleave=()=>$('compose').classList.remove('over');
$('compose').ondrop=e=>{e.preventDefault();$('compose').classList.remove('over');addFiles([...e.dataTransfer.files]);};
$('stream').onchange=e=>{
  if(!editing||busy||!e.target.matches('.editPicker'))return;
  for(const file of e.target.files){
    const index=editing.attachments.findIndex(a=>a.name===file.name);
    if(index<0)editing.attachments.push({name:file.name,file});
    else editing.attachments[index]={name:file.name,file};
  }
  e.target.value='';chatKey='';renderChat();
};
async function submitEdit(body){
  const draft=editing, original=task.messages.data.find(m=>m.id===draft.id).files||[];
  if(draft.attachments.some(a=>a.missing))throw Error('Remove unavailable attachments or select files with the same names.');
  const changed=draft.attachments.some((a,i)=>a.file||a.name!==original[i])||original.length!==draft.attachments.length;
  if(!changed)return api(endpoint(task.id,'edit'),body);
  const attachments=draft.attachments.map(a=>a.file?{name:a.name,size:a.file.size}:{name:a.name,id:a.id});
  const parts=[JSON.stringify({...body,attachments})+'\n',...draft.attachments.filter(a=>a.file).map(a=>a.file)];
  const res=await fetch(endpoint(task.id,'edit'),{method:'POST',body:new Blob(parts,{type:'application/octet-stream'})});
  const result=await res.json();if(!res.ok)throw Error(result.error||'Could not submit attachments');
  return result;
}
$('stream').oninput=e=>{if(editing&&e.target.matches('.inlineEdit textarea'))editing.text=e.target.value;};
$('stream').onclick=e=>{
  if(e.target.closest('.prose a, .mdCode, .mdTable'))return;
  const toggle=e.target.closest('.foldToggle');
  if(toggle){toggleMessage(toggle);return;}
  const action=e.target.closest('[data-action]'), article=action?.closest('[data-msg]');
  if(!article||busy||task.active||fileOperations().size)return;
  const id=article.dataset.msg, op=action.dataset.action;
  if(op==='edit'){
    if(action.matches('.bubble') && !window.getSelection().isCollapsed)return;
    const message=task.messages.data.find(m=>m.id===id);
    editing={id,text:message.text,attachments:(message.files||[]).map(name=>{
      const item=task.files.find(f=>f.name===name);return {name,id:item?.id||'',missing:!item};
    })};renderChat();
    const field=$('stream').querySelector('.inlineEdit textarea');field.focus();field.setSelectionRange(field.value.length,field.value.length);return;
  }
  if(op==='attach-edit'){article.querySelector('.editPicker').click();return;}
  if(op==='detach'){editing.attachments.splice(Number(action.dataset.index),1);renderChat();return;}
  if(op==='discard'){editing=null;renderChat();return;}
  if(op==='resend'&&!editing?.text.trim()){notify('Enter a message.');return;}
  const body={branch:task.branch,message:id};
  if(op==='version')body.target=action.dataset.target;
  if(op==='resend')body.text=editing.text;
  act(async()=>{
    task=op==='version'?await api(endpoint(task.id,op),body):await sendTurn('dataModel',op==='resend'?'edit':op,body);
    editing=null;chatKey='';
  });
};
$('stop').onclick=()=>act(async()=>{
  const active=task.active;
  if(active?.request.kind==='data')
    task=await api(endpoint(task.id,'stop'),{branch:task.branch,job:active.id});
});
$('send').onclick=()=>act(send);
// Older browsers need a measured height when restoring a draft or wrapping to a new width.
const nativeFieldSizing=CSS.supports('field-sizing','content');
let lastFit={};
function fitDataMessage(){
  if(nativeFieldSizing||$('dataPanel').hidden)return;
  const field=$('message'), width=field.clientWidth;
  if(lastFit.value===field.value && lastFit.width===width)return;
  lastFit={value:field.value,width};
  field.style.height='auto';
  field.style.height=field.scrollHeight+'px';
}
window.addEventListener('resize',fitDataMessage);
$('message').onkeydown=e=>{if(!e.isComposing && (e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!$('send').disabled){e.preventDefault();$('send').click();}};
$('message').onfocus=prewarm;
$('message').oninput=()=>{if(task){const id=task.id,text=$('message').value;localStorage.setItem('draft:'+id,text);
  clearTimeout(timers.get(id));timers.set(id,setTimeout(()=>api(endpoint(id,'draft'),{text}).catch(e=>notify(e.message)),500));}
  renderChat();
};
(async()=>{
  if(history.state?.dsagent){
    $('dataPanel').hidden=true;
    $('heading').textContent='Loading task…';
  }else{
    showEmpty();
    $('message').focus({preventScroll:true});
  }
  try{await refresh();}
  catch(e){notify(e.message);}
  while(true){await new Promise(r=>setTimeout(r,task?.active?.request.kind==="data"?400:2300));try{await refresh();}catch{notify('Connection lost. Reconnecting');}}
})();
