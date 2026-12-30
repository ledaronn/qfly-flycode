import {createHabitat} from './fly.js';
const $=id=>document.getElementById(id);
let state=null,lastRevision=-1,busy=false,habitat;
let brain=null,brainLoading=false;
async function updateBrain(next){
  if(!next.neural){$('brain-status').textContent='Yeni sunucu gerekli';$('brain-coverage').textContent='Bu sunucu nöron telemetrisini desteklemiyor.';return;}
  if(brain){brain.update(next);return;}
  if(brainLoading)return;brainLoading=true;
  try{const {createBrain}=await import('./brain.js');brain=await createBrain($('brain-scene'));brain.update(state);}
  catch(error){$('brain-error').hidden=false;$('brain-error').textContent='Beyin görünümü açılamadı: '+error.message;console.error(error);}
}
try{habitat=createHabitat($('scene'));}catch(error){$('scene-error').hidden=false;$('scene-error').textContent='3D görüntü açılamadı. Tarayıcıda donanım hızlandırmasını açın.';console.error(error);}
const labels={INPUT:'IN',CONST_0:'C0',CONST_1:'C1',ADD:'ADD',SUB:'SUB',MUL:'MUL',OUTPUT:'OUT',STOP:'END'};
for(const [token,label] of Object.entries(labels)){
  const col=document.createElement('div');col.className='population';col.dataset.token=token;
  const track=document.createElement('div');track.className='bar-track';const bar=document.createElement('div');bar.className='bar';track.append(bar);
  const text=document.createElement('small');text.textContent=label;col.append(track,text);$('activity').append(col);
}
function message(text){$('message').hidden=!text;$('message').textContent=text||'';}
function renderPolicy(next){
  $('policy-panel').hidden=!next.repetition;
  const policy=next.policy;
  $('exploration-control').hidden=!next.supports_exploration;
  $('exploration').checked=!!next.exploration;
  $('exploration').disabled=busy||next.running||(next.program.length>0&&!next.result);
  $('exploration-note').textContent=next.exploration?'Komutlar daha geniş denenir. Çıktı üretilmeden bitirme seçilemez; komut sınırına ulaşmak hâlâ başarısızlıktır.':'Mevcut seçim ayarları kullanılıyor. Geniş keşif programlar arasında açılabilir; öğrenilmiş ağırlıkları silmez.';
  $('policy-step').textContent=policy?`${policy.position+1}. komut · ${policy.selected} seçildi`:'İlk yeni seçim bekleniyor';
  $('policy-probabilities').replaceChildren();
  if(policy){
    next.actions.forEach((action,i)=>{
      const row=document.createElement('div');row.className='policy-row'+(action===policy.selected?' selected':'');
      const label=document.createElement('span');label.textContent=action;
      const meter=document.createElement('meter');meter.min=0;meter.max=1;meter.value=policy.probabilities[i];meter.setAttribute('aria-label',action+' seçilme olasılığı');
      const value=document.createElement('span');value.textContent=policy.allowed[i]?`%${(policy.probabilities[i]*100).toFixed(1)}`:'İzin yok';
      row.append(label,meter,value);$('policy-probabilities').append(row);
    });
    $('policy-description').textContent=`Son seçimde en yüksek olasılık %${(policy.max_probability*100).toFixed(1)}. Seçeneklere yayılma %${(policy.normalized_entropy*100).toFixed(0)} (yüksek değer: daha geniş seçim).`;
  }else $('policy-description').textContent='Komut olasılıkları bir sonraki nöral adımda ölçülecek. Önceki seçim için tahmin gösterilmez.';
  const r=next.repetition;
  $('repetition-summary').textContent=r?.episodes?`Son ${r.episodes} program: ${r.unique_programs} farklı kod, ${r.empty_outputs} boş çıktı, ${r.successes} başarı. En sık programın payı %${(r.dominant_fraction*100).toFixed(0)}. Toplama/çıkarma/çarpma: ${r.arithmetic_commands} komut.`:'Yeni tamamlanan programlarla tekrar ölçümü başlayacak.';
}
function chart(history){
  const canvas=$('reward-chart'),rect=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio,2);
  canvas.width=Math.max(1,rect.width*dpr);canvas.height=Math.max(1,rect.height*dpr);const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
  const w=rect.width,h=rect.height;ctx.strokeStyle='#29404c';ctx.setLineDash([3,5]);ctx.beginPath();ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();ctx.setLineDash([]);
  history.forEach((item,i)=>{const x=history.length===1?w/2:5+i/Math.max(10,history.length-1)*(w-10),y=h/2-item.reward*(h/2-6);ctx.strokeStyle=item.reward>0?'#8ae3bb':'#f38e83';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(x,h/2);ctx.lineTo(x,y);ctx.stroke();ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();ctx.arc(x,y,2.5,0,Math.PI*2);ctx.fill();});
}
function render(next){
  state=next;$('connection').className='connection';$('connection').replaceChildren(Object.assign(document.createElement('i'),{}),document.createTextNode('Yerel bağlantı'));
  updateBrain(next);
  if(next.revision===lastRevision)return;lastRevision=next.revision;
  renderPolicy(next);
  const fmt=n=>n.toLocaleString('tr-TR');$('neurons').textContent=fmt(next.neuron_count);$('edges').textContent=fmt(next.edge_count);$('episodes').textContent=next.episode;
  $('success-count').textContent=`${next.successes} başarılı program`;$('spikes').textContent=fmt(next.spikes);
  $('token-count').textContent=`${next.program.length} / ${next.program_limit||8} komut`;$('updates').textContent=`${next.updates} güncelleme`;
  $('episode-limit').textContent=`/ ${next.limit}`;
  $('learning-label').textContent=next.learning?'Öğrenme açık':'Yalnızca değerlendirme';$('learning').checked=next.learning;$('speed').value=String(next.interval);
  const phases={ready:'Hazır',coding:'Kod yazıyor',success:'Başarılı',failure:'Yeniden deneyecek',error:'Durduruldu'};
  $('phase').textContent=next.running?phases[next.phase]:next.phase==='ready'?'Hazır':'Duraklatıldı';$('phase').className='pill '+(next.phase==='failure'?'failure':'');
  $('action-caption').textContent=next.token?`${next.token} seçildi · ${next.program.length}. komut`:'Sinek ilk komutunu seçmeye hazır.';
  $('task').value=next.task;$('task').disabled=next.running;
  $('task').querySelector('[value="mixed"]').disabled=!next.supports_mixed;
  for(const option of $('task').querySelectorAll('[data-arithmetic]'))option.disabled=!next.supports_arithmetic;
  $('active-task').textContent=next.active_task_title||next.task_title;
  const taskKinds=next.task_kinds||(next.task==='mixed'?['identity','constant_one','constant_zero']:[]);
  $('lesson-note').textContent=taskKinds.length?`Her ${taskKinds.length} denemede ${taskKinds.length} görev. İpucu: örnekler.`:'Çözüm için üç örnek.';
  $('lesson-examples').replaceChildren(...next.examples.map(example=>{const chip=document.createElement('span');chip.className='example-pair';chip.textContent=`${example.input} → ${example.expected}`;return chip;}));
  $('task-scores').hidden=!taskKinds.length;$('task-scores').replaceChildren();
  for(const kind of taskKinds){
    const label=next.task_labels?.[kind]||{identity:'Girdiyi ver',constant_one:'1 üret',constant_zero:'0 üret'}[kind];
    const count=next.per_task?.[kind]||{attempts:0,successes:0};const item=document.createElement('div');item.className='task-score'+(next.active_task===kind?' current':'');
    const title=document.createElement('span');title.textContent=label;const value=document.createElement('b');value.textContent=`${count.successes} / ${count.attempts}`;item.title='Başarılı / tamamlanan deneme';item.append(title,value);$('task-scores').append(item);
  }
  $('start').textContent=next.running?'Ⅱ Duraklat':'▶ Başlat';$('start').disabled=busy||next.episode>=next.limit;
  $('step').disabled=busy||next.running||next.episode>=next.limit;$('reset').disabled=busy||next.running;
  const locked=next.running||(next.program.length>0&&!next.result);$('learning').disabled=locked;$('speed').disabled=locked;
  $('continuation-controls').hidden=!next.supports_continuation;
  $('reset').textContent=next.supports_continuation?'↻ Yeni tur · öğrenmeyi koru':'↻ Yeni oturum';
  $('reset').disabled=busy||locked;$('task').disabled=locked;
  $('program-budget').value=String(next.max_tokens||8);$('program-budget').disabled=locked;
  $('checkpoint-status').textContent=next.checkpoint_status||'';$('fresh-model').disabled=busy||next.running;
  $('code').replaceChildren();const lines=next.source.trimEnd().split('\n');
  lines.forEach((line,index)=>{const row=document.createElement('div');row.className='code-line'+(index===lines.length-1&&next.token?' active':'');const no=document.createElement('span');no.className='line-no';no.textContent=index+1;const text=document.createElement('span');text.className='line-text';text.textContent=line;row.append(no,text);$('code').append(row);});
  $('code').scrollTop=$('code').scrollHeight;
  $('examples').textContent=next.examples.map(t=>`${t.input} → ${t.expected}`).join('   ·   ');
  $('test-empty').hidden=!!next.result;$('tests').hidden=!next.result;
  if(next.result){const result=next.result;$('reward').textContent=(result.reward>0?'+':'')+result.reward.toFixed(2);$('reward').className=result.reward>0?'positive':'negative';$('reward-label').textContent=result.success?'Tüm testler geçti':'Sonuç öğrenmeye geri verildi';$('test-summary').textContent=`${result.passed} / ${result.total} geçti`;
    const body=$('tests').querySelector('tbody');body.replaceChildren();for(const test of result.tests){const row=document.createElement('tr');if(!test.passed)row.className='failed';for(const value of [test.input,test.expected,test.actual??'—',test.passed?'✓ Geçti':'× '+test.status]){const cell=document.createElement('td');cell.textContent=value;row.append(cell);}body.append(row);}
  }else{$('test-summary').textContent='Python çalıştırıcısı';if(!next.episode){$('reward').textContent='—';$('reward').className='';$('reward-label').textContent='İlk deneme bekleniyor';}}
  [...$('activity').children].forEach((col,i)=>{col.querySelector('.bar').style.height=`${next.activity[i]*100}%`;col.querySelector('.bar-track').classList.toggle('selected',col.dataset.token===next.token);col.title=`${col.dataset.token}: ${(next.activity[i]*100).toFixed(1)}%`;});
  $('session-path').textContent=next.session;$('session-path').title=next.session;chart(next.history);habitat?.update(next);if(next.error)message(next.error);
}
async function command(payload){
  if(busy)return;busy=true;message('');
  try{const response=await fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});const result=await response.json();if(!response.ok)throw Error(result.error||'İşlem yapılamadı');lastRevision=-1;render(result);}catch(error){message(error.message);}finally{busy=false;if(state){lastRevision=-1;render(state);}}
}
$('start').onclick=()=>command({action:state?.running?'pause':'start'});$('step').onclick=()=>command({action:'step'});$('reset').onclick=()=>command({action:state?.supports_continuation?'next_round':'reset',task:$('task').value});$('task').onchange=()=>command({action:state?.supports_continuation?'next_round':'reset',task:$('task').value});
$('fresh-model').onclick=()=>command({action:'reset',task:$('task').value});
$('program-budget').onchange=()=>command({action:'settings',max_tokens:Number($('program-budget').value)});
$('exploration').onchange=()=>command({action:'settings',exploration:$('exploration').checked});
$('learning').onchange=()=>command({action:'settings',learning:$('learning').checked});$('speed').onchange=()=>command({action:'settings',interval:Number($('speed').value)});
$('download').onclick=()=>{if(!state)return;const url=URL.createObjectURL(new Blob([state.source],{type:'text/x-python'}));const a=document.createElement('a');a.href=url;a.download='fly-solve.py';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
window.addEventListener('resize',()=>state&&chart(state.history));
async function poll(){try{const response=await fetch('/api/state');if(!response.ok)throw Error('Sunucuya ulaşılamıyor');render(await response.json());}catch(error){$('connection').className='connection offline';$('connection').textContent='Bağlantı yok';$('brain-status').textContent='Bağlantı yok · son ölçüm';}finally{setTimeout(poll,250);}}
poll();
