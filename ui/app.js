import {createHabitat} from './fly.js';
import {applyStaticTranslations,dict,getLang,locale,onLangChange,setLang,t} from './i18n.js';

const $=id=>document.getElementById(id);
let state=null,lastRevision=-1,busy=false,habitat;
let brain=null,brainLoading=false;

applyStaticTranslations();
for(const btn of document.querySelectorAll('[data-lang-btn]')){
  btn.addEventListener('click',()=>setLang(btn.dataset.langBtn));
}
onLangChange(()=>{
  if(state){lastRevision=-1;render(state);}
  brain?.refreshLanguage?.();
});

async function updateBrain(next){
  if(!next.neural){$('brain-status').textContent=t('brain_no_telemetry');$('brain-coverage').textContent=t('brain_no_telemetry_sub');return;}
  if(brain){brain.update(next);return;}
  if(brainLoading)return;brainLoading=true;
  try{const {createBrain}=await import('./brain.js');brain=await createBrain($('brain-scene'));brain.update(state);}
  catch(error){$('brain-error').hidden=false;$('brain-error').textContent=t('brain_open_err')+error.message;console.error(error);}
}
try{habitat=createHabitat($('scene'));}catch(error){$('scene-error').hidden=false;$('scene-error').textContent=t('scene_open_err');console.error(error);}

const labels={INPUT:'IN',CONST_0:'C0',CONST_1:'C1',ADD:'ADD',SUB:'SUB',MUL:'MUL',OUTPUT:'OUT',STOP:'END'};
for(const [token,label] of Object.entries(labels)){
  const col=document.createElement('div');col.className='population';col.dataset.token=token;
  const track=document.createElement('div');track.className='bar-track';const bar=document.createElement('div');bar.className='bar';track.append(bar);
  const text=document.createElement('small');text.textContent=label;col.append(track,text);$('activity').append(col);
}
function message(text){$('message').hidden=!text;$('message').textContent=text||'';}

function renderPolicy(next){
  const tr=getLang()==='tr';
  $('policy-panel').hidden=!next.repetition;
  const policy=next.policy;
  $('exploration-control').hidden=!next.supports_exploration;
  $('exploration').checked=!!next.exploration;
  $('exploration').disabled=busy||next.running||(next.program.length>0&&!next.result);
  $('exploration-note').textContent=next.exploration?t('exploration_on_note'):t('exploration_off_note');
  $('policy-step').textContent=policy?(tr?`${policy.position+1}. komut · ${policy.selected} seçildi`:`Step ${policy.position+1} · ${policy.selected} selected`):t('policy_waiting');
  $('policy-probabilities').replaceChildren();
  if(policy){
    next.actions.forEach((action,i)=>{
      const row=document.createElement('div');row.className='policy-row'+(action===policy.selected?' selected':'');
      const label=document.createElement('span');label.textContent=action;
      const meter=document.createElement('meter');meter.min=0;meter.max=1;meter.value=policy.probabilities[i];meter.setAttribute('aria-label',action+(tr?' seçilme olasılığı':' selection probability'));
      const value=document.createElement('span');value.textContent=policy.allowed[i]?(tr?`%${(policy.probabilities[i]*100).toFixed(1)}`:`${(policy.probabilities[i]*100).toFixed(1)}%`):t('not_allowed');
      row.append(label,meter,value);$('policy-probabilities').append(row);
    });
    $('policy-description').textContent=tr
      ?`Son seçimde en yüksek olasılık %${(policy.max_probability*100).toFixed(1)}. Seçeneklere yayılma %${(policy.normalized_entropy*100).toFixed(0)} (yüksek değer: daha geniş seçim).`
      :`Top probability at last selection: ${(policy.max_probability*100).toFixed(1)}%. Distribution spread: ${(policy.normalized_entropy*100).toFixed(0)}% (higher = broader choice).`;
  }else $('policy-description').textContent=t('policy_desc_default');
  const r=next.repetition;
  $('repetition-summary').textContent=r?.episodes
    ?(tr
      ?`Son ${r.episodes} program: ${r.unique_programs} farklı kod, ${r.empty_outputs} boş çıktı, ${r.successes} başarı. En sık programın payı %${(r.dominant_fraction*100).toFixed(0)}. Toplama/çıkarma/çarpma: ${r.arithmetic_commands} komut.`
      :`Last ${r.episodes} programs: ${r.unique_programs} unique, ${r.empty_outputs} empty outputs, ${r.successes} succeeded. Most frequent share: ${(r.dominant_fraction*100).toFixed(0)}%. Arithmetic ops: ${r.arithmetic_commands}.`)
    :t('rep_waiting');
}

function chart(history){
  const canvas=$('reward-chart'),rect=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio,2);
  canvas.width=Math.max(1,rect.width*dpr);canvas.height=Math.max(1,rect.height*dpr);const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
  const w=rect.width,h=rect.height;ctx.strokeStyle='#29404c';ctx.setLineDash([3,5]);ctx.beginPath();ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();ctx.setLineDash([]);
  history.forEach((item,i)=>{const x=history.length===1?w/2:5+i/Math.max(10,history.length-1)*(w-10),y=h/2-item.reward*(h/2-6);ctx.strokeStyle=item.reward>0?'#8ae3bb':'#f38e83';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x,h/2);ctx.lineTo(x,y);ctx.stroke();ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();ctx.arc(x,y,2.5,0,Math.PI*2);ctx.fill();});
}

function render(next){
  const tr=getLang()==='tr', d=dict();
  state=next;$('connection').className='connection';$('connection').replaceChildren(Object.assign(document.createElement('i'),{}),document.createTextNode(t('local_connection')));
  updateBrain(next);
  if(next.revision===lastRevision)return;lastRevision=next.revision;
  renderPolicy(next);
  const fmt=n=>n.toLocaleString(locale());
  $('neurons').textContent=fmt(next.neuron_count);$('edges').textContent=fmt(next.edge_count);$('episodes').textContent=next.episode;
  $('success-count').textContent=tr?`${next.successes} başarılı program`:`${next.successes} succeeded`;
  $('spikes').textContent=fmt(next.spikes);
  $('token-count').textContent=tr?`${next.program.length} / ${next.program_limit||8} komut`:`${next.program.length} / ${next.program_limit||8} commands`;
  $('updates').textContent=tr?`${next.updates} güncelleme`:`${next.updates} updates`;
  $('episode-limit').textContent=`/ ${next.limit}`;
  $('learning-label').textContent=next.learning?t('learning_on'):t('eval_only');
  $('learning').checked=next.learning;$('speed').value=String(next.interval);
  $('phase').textContent=next.running?(d.phases[next.phase]||next.phase):next.phase==='ready'?d.phases.ready:d.phases.paused;
  $('phase').className='pill '+(next.phase==='failure'?'failure':'');
  $('action-caption').textContent=next.token?(tr?`${next.token} seçildi · ${next.program.length}. komut`:`${next.token} selected · command #${next.program.length}`):t('ready_first_cmd');
  $('task').value=next.task;$('task').disabled=next.running;
  $('task').querySelector('[value="mixed"]').disabled=!next.supports_mixed;
  for(const option of $('task').querySelectorAll('[data-arithmetic]'))option.disabled=!next.supports_arithmetic;
  const activeKey=next.active_task||next.task;
  $('active-task').textContent=d.task_titles[activeKey]||next.active_task_title||next.task_title;
  const taskKinds=next.task_kinds||(next.task==='mixed'?['identity','constant_one','constant_zero']:[]);
  $('lesson-note').textContent=taskKinds.length
    ?(tr?`Her ${taskKinds.length} denemede ${taskKinds.length} görev. İpucu: örnekler.`:`${taskKinds.length} tasks per ${taskKinds.length}-trial block. Cue: examples.`)
    :t('three_examples');
  $('lesson-examples').replaceChildren(...next.examples.map(example=>{const chip=document.createElement('span');chip.className='example-pair';chip.textContent=`${example.input} → ${example.expected}`;return chip;}));
  $('task-scores').hidden=!taskKinds.length;$('task-scores').replaceChildren();
  for(const kind of taskKinds){
    const label=d.task_short[kind]||next.task_labels?.[kind]||kind;
    const count=next.per_task?.[kind]||{attempts:0,successes:0};const item=document.createElement('div');item.className='task-score'+(next.active_task===kind?' current':'');
    const title=document.createElement('span');title.textContent=label;const value=document.createElement('b');value.textContent=`${count.successes} / ${count.attempts}`;item.title=t('task_score_title');item.append(title,value);$('task-scores').append(item);
  }
  $('start').textContent=next.running?t('pause_btn'):t('start_btn');$('start').disabled=busy||next.episode>=next.limit;
  $('step').disabled=busy||next.running||next.episode>=next.limit;$('reset').disabled=busy||next.running;
  const locked=next.running||(next.program.length>0&&!next.result);$('learning').disabled=locked;$('speed').disabled=locked;
  $('continuation-controls').hidden=!next.supports_continuation;
  $('reset').textContent=next.supports_continuation?t('new_round'):t('new_session');
  $('reset').disabled=busy||locked;$('task').disabled=locked;
  $('program-budget').value=String(next.max_tokens||8);$('program-budget').disabled=locked;
  const rawCp=next.checkpoint_status||'';
  $('checkpoint-status').textContent=d.checkpoint_map[rawCp]||rawCp;
  $('fresh-model').disabled=busy||next.running;
  $('code').replaceChildren();const lines=next.source.trimEnd().split('\n');
  lines.forEach((line,index)=>{const row=document.createElement('div');row.className='code-line'+(index===lines.length-1&&next.token?' active':'');const no=document.createElement('span');no.className='line-no';no.textContent=index+1;const text=document.createElement('span');text.className='line-text';text.textContent=line;row.append(no,text);$('code').append(row);});
  $('code').scrollTop=$('code').scrollHeight;
  $('examples').textContent=next.examples.map(e=>`${e.input} → ${e.expected}`).join('   ·   ');
  $('test-empty').hidden=!!next.result;$('tests').hidden=!next.result;
  if(next.result){
    const result=next.result;$('reward').textContent=(result.reward>0?'+':'')+result.reward.toFixed(2);$('reward').className=result.reward>0?'positive':'negative';
    $('reward-label').textContent=result.success?t('all_passed'):t('feedback_returned');
    $('test-summary').textContent=tr?`${result.passed} / ${result.total} geçti`:`${result.passed} / ${result.total} passed`;
    const body=$('tests').querySelector('tbody');body.replaceChildren();
    for(const test of result.tests){const row=document.createElement('tr');if(!test.passed)row.className='failed';for(const value of [test.input,test.expected,test.actual??'—',test.passed?t('passed_badge'):'× '+test.status]){const cell=document.createElement('td');cell.textContent=value;row.append(cell);}body.append(row);}
  }else{$('test-summary').textContent=t('python_runner');if(!next.episode){$('reward').textContent='—';$('reward').className='';$('reward-label').textContent=t('waiting_first_trial');}}
  [...$('activity').children].forEach((col,i)=>{col.querySelector('.bar').style.height=`${next.activity[i]*100}%`;col.querySelector('.bar-track').classList.toggle('selected',col.dataset.token===next.token);col.title=`${col.dataset.token}: ${(next.activity[i]*100).toFixed(1)}%`;});
  $('session-path').textContent=next.session;$('session-path').title=next.session;chart(next.history);habitat?.update(next);if(next.error)message(next.error);
}

async function command(payload){
  if(busy)return;busy=true;message('');
  try{const response=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const result=await response.json();if(!response.ok)throw Error(result.error||t('action_failed'));lastRevision=-1;render(result);}catch(error){message(error.message);}finally{busy=false;if(state){lastRevision=-1;render(state);}}
}
$('start').onclick=()=>command({action:state?.running?'pause':'start'});$('step').onclick=()=>command({action:'step'});$('reset').onclick=()=>command({action:state?.supports_continuation?'next_round':'reset',task:$('task').value});$('task').onchange=()=>command({action:state?.supports_continuation?'next_round':'reset',task:$('task').value});
$('fresh-model').onclick=()=>command({action:'reset',task:$('task').value});
$('program-budget').onchange=()=>command({action:'settings',max_tokens:Number($('program-budget').value)});
$('exploration').onchange=()=>command({action:'settings',exploration:$('exploration').checked});
$('learning').onchange=()=>command({action:'settings',learning:$('learning').checked});$('speed').onchange=()=>command({action:'settings',interval:Number($('speed').value)});
$('download').onclick=()=>{if(!state)return;const url=URL.createObjectURL(new Blob([state.source],{type:'text/x-python'}));const a=document.createElement('a');a.href=url;a.download='fly-solve.py';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
window.addEventListener('resize',()=>state&&chart(state.history));
async function poll(){try{const response=await fetch('/api/state');if(!response.ok)throw Error(t('server_unreachable'));render(await response.json());}catch(error){$('connection').className='connection offline';$('connection').textContent=t('offline');$('brain-status').textContent=t('offline_brain');}finally{setTimeout(poll,250);}}
poll();
