import * as THREE from './vendor/three.module.js';

// No synthetic spikes or force-layout coordinates: all colors use API measurements.
export async function createBrain(container) {
  const $=id=>document.getElementById(id);
  const response=await fetch('/api/brain');
  if(!response.ok)throw Error('Beyin geometrisi alınamadı.');
  const geo=await response.json(), n=geo.ids.length;
  const scene=new THREE.Scene(), camera=new THREE.PerspectiveCamera(40,1,.01,200);
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));container.prepend(renderer.domElement);
  const mapped=[], vertexOf=new Int32Array(n).fill(-1), coords=[];
  const rawBox=new THREE.Box3();
  geo.positions.forEach(p=>{if(p)rawBox.expandByPoint(new THREE.Vector3(...p));});
  const center=rawBox.isEmpty()?new THREE.Vector3():rawBox.getCenter(new THREE.Vector3());
  const scale=rawBox.isEmpty()?1:8/Math.max(...rawBox.getSize(new THREE.Vector3()).toArray(),1);
  const positions=geo.positions.map((p,i)=>{
    if(!p)return null;
    const v=new THREE.Vector3((p[0]-center.x)*scale,-(p[2]-center.z)*scale,-(p[1]-center.y)*scale);
    vertexOf[i]=mapped.length;mapped.push(i);coords.push(...v.toArray());return v;
  });
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(coords,3));
  const colors=new Float32Array(coords.length), sizes=new Float32Array(mapped.length);
  geometry.setAttribute('color',new THREE.BufferAttribute(colors,3));geometry.setAttribute('pointSize',new THREE.BufferAttribute(sizes,1));
  const material=new THREE.ShaderMaterial({transparent:true,depthWrite:false,vertexColors:true,
    vertexShader:'attribute float pointSize; varying vec3 tint; varying float shown; void main(){tint=color; shown=step(0.1,pointSize); gl_PointSize=max(1.0,pointSize); gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
    fragmentShader:'varying vec3 tint; varying float shown; void main(){float d=length(gl_PointCoord-0.5)*2.0; if(d>1.0 || shown<0.5)discard; gl_FragColor=vec4(tint,1.0-smoothstep(0.35,1.0,d));\n#include <colorspace_fragment>\n}'});
  const points=new THREE.Points(geometry,material);scene.add(points);
  const edgePositions=[];geo.edges.forEach(([a,b])=>{edgePositions.push(...positions[a].toArray(),...positions[b].toArray());});
  const edgeGeometry=new THREE.BufferGeometry();edgeGeometry.setAttribute('position',new THREE.Float32BufferAttribute(edgePositions,3));
  const lines=new THREE.LineSegments(edgeGeometry,new THREE.LineBasicMaterial({color:0x467b88,transparent:true,opacity:.11,depthWrite:false}));
  lines.visible=false;scene.add(lines);
  const marker=new THREE.Mesh(new THREE.SphereGeometry(.035,12,8),new THREE.MeshBasicMaterial({color:0xffffff,wireframe:true}));marker.visible=false;scene.add(marker);
  let latest=null,selected=-1,mode='spikes',filter='all',frame=0,yaw=0,pitch=0,distance=10,focus=new THREE.Vector3(),full=false,drag=null,needsPaint=true;
  const classColors={ol_intrinsic:'#879ff0',cb_intrinsic:'#7ee4bd',vnc_intrinsic:'#eea778',visual_projection:'#bf8cf2'};
  const cold=new THREE.Color('#477aab'),warm=new THREE.Color('#ffd67b'),silent=new THREE.Color('#3c657c');
  const byId=new Map(geo.ids.map((id,i)=>[String(id),i]));
  function focusView(){
    const box=new THREE.Box3();positions.forEach((v,i)=>{if(v&&(full||/^(ol_|cb_|visual_)/.test(geo.classes[i])))box.expandByPoint(v);});
    if(box.isEmpty())positions.forEach(v=>{if(v)box.expandByPoint(v);});
    if(!box.isEmpty()){
      box.getCenter(focus);const size=box.getSize(new THREE.Vector3());
      distance=Math.max(size.y,size.x/Math.max(camera.aspect,.1),size.z)*1.65+.6;
    }
    yaw=0;pitch=0;$('brain-view-label').textContent=full?'Beyin ve ventral sinir kordonu':'Baş bölgesine odaklı';
    $('brain-focus').textContent=full?'Baş bölgesi':'Tüm CNS';needsPaint=true;
  }
  function selectedInfo(){
    if(selected<0)return;
    const i=selected, data=latest?.neural;
    $('brain-selection').textContent=`${geo.ids[i]} · ${geo.types[i]||'Tip belirtilmemiş'}\n${geo.classes[i]||'Sınıf belirtilmemiş'} · ${geo.roles[i]}\n${data?.counts[i]??0} spike / son pencere · ${data?.voltage_mv[i]??'—'} mV (pencere sonu)${positions[i]?'':'\nSoma konumu yok; haritada çizilmiyor.'}`;
    marker.visible=!!positions[i];if(positions[i])marker.position.copy(positions[i]);needsPaint=true;
  }
  function trace(){
    const canvas=$('brain-trace'), rect=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio,2);
    canvas.width=Math.max(1,rect.width*dpr);canvas.height=Math.max(1,rect.height*dpr);
    const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
    const values=latest?.neural.trace||[],max=Math.max(...values,1),w=rect.width,h=rect.height;
    ctx.fillStyle='#617d8c';ctx.font='10px Consolas';ctx.fillText(`${max} spike / ms`,0,11);
    values.forEach((v,i)=>{const bw=w/values.length, bh=v/max*(h-30);ctx.fillStyle=frame===i+1?'#ffd67b':'#72cdb5';ctx.fillRect(i*bw+2,h-14-bh,Math.max(1,bw-4),bh);});
    ctx.fillStyle='#617d8c';ctx.fillText('0 ms',0,h-1);ctx.fillText(`${values.length} ms`,Math.max(0,w-34),h-1);
  }
  function paint(){
    const data=latest?.neural, tick=frame?new Set(data?.frames[frame-1]||[]):null;
    mapped.forEach((i,v)=>{
      const count=data?.counts[i]||0,active=tick?tick.has(i):count>0;
      const visible=filter==='all'||(filter==='active'&&active)||(filter==='input'&&geo.roles[i]==='input')||(filter==='output'&&!['input','internal'].includes(geo.roles[i]));
      let color=silent;
      if(mode==='voltage')color=cold.clone().lerp(warm,Math.max(0,Math.min(1,((data?.voltage_mv[i]??-70)+70)/20)));
      else if(mode==='anatomy')color=new THREE.Color(classColors[geo.classes[i]]||'#cc82a7');
      else if(active)color=new THREE.Color('#79ebc1').lerp(warm,tick?.has(i)?1:Math.min(1,count/4));
      colors.set(color.toArray(),v*3);sizes[v]=visible?(active&&mode==='spikes'?5:2.6)*Math.min(devicePixelRatio,2):0;
    });
    geometry.attributes.color.needsUpdate=true;geometry.attributes.pointSize.needsUpdate=true;
    lines.visible=$('brain-edges').checked&&filter==='all';
    $('brain-legend').textContent=mode==='voltage'?'−70 mV mavi → −50 mV sarı · pencere sonu':mode==='anatomy'?'Mor: optik · Yeşil: merkez · Turuncu: VNC · Pembe: diğer':'Sönük: sessiz · Turkuaz → sarı: daha çok spike';
    $('brain-frame').disabled=mode!=='spikes'||!data?.frames.length;
    $('brain-frame-label').textContent=frame&&mode==='spikes'?`${frame-1}–${frame} ms · kaydedilmiş kare`:'Tüm pencere';
    trace();selectedInfo();needsPaint=true;
    container.dataset.sequence=String(data?.sequence??0);
    container.dataset.active=String(data?.active_neurons??0);
  }
  $('brain-mode').addEventListener('change',e=>{mode=e.target.value;frame=0;$('brain-frame').value='0';paint();});
  $('brain-filter').addEventListener('change',e=>{filter=e.target.value;paint();});
  $('brain-edges').addEventListener('change',paint);
  $('brain-frame').addEventListener('input',e=>{frame=Number(e.target.value);paint();});
  $('brain-focus').addEventListener('click',()=>focusView(full=!full));
  $('brain-search').addEventListener('submit',e=>{e.preventDefault();const i=byId.get($('brain-id').value.trim());if(i===undefined){$('brain-selection').textContent='Bu kimlik çalışan 10.000 nöronluk alt ağda yok.';return;}selected=i;selectedInfo();});
  const canvas=renderer.domElement,raycaster=new THREE.Raycaster();raycaster.params.Points.threshold=.045;
  canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY};canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{if(drag){yaw-=(e.clientX-drag.x)*.006;pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-drag.y)*.006));drag.x=e.clientX;drag.y=e.clientY;needsPaint=true;}});
  canvas.addEventListener('pointerup',e=>{
    if(drag&&Math.hypot(e.clientX-drag.startX,e.clientY-drag.startY)<5){
      const rect=canvas.getBoundingClientRect();raycaster.setFromCamera(new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1,1-(e.clientY-rect.top)/rect.height*2),camera);
      const hit=raycaster.intersectObject(points).find(h=>sizes[h.index]>0);
      if(hit){selected=mapped[hit.index];$('brain-id').value=String(geo.ids[selected]);selectedInfo();}
    }drag=null;
  });
  canvas.addEventListener('pointercancel',()=>drag=null);
  canvas.addEventListener('wheel',e=>{e.preventDefault();distance=Math.min(35,Math.max(.4,distance*Math.exp(e.deltaY*.001)));needsPaint=true;},{passive:false});
  const resize=()=>{const w=container.clientWidth,h=container.clientHeight;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();focusView();trace();};
  new ResizeObserver(resize).observe(container);resize();
  $('brain-coverage').textContent=`${geo.positioned.toLocaleString('tr-TR')} konum · ${geo.missing_positions.toLocaleString('tr-TR')} eksik · ${geo.edges.length.toLocaleString('tr-TR')} örnek bağlantı`;
  renderer.setAnimationLoop(()=>{
    if(!needsPaint||document.hidden)return;needsPaint=false;
    camera.position.set(focus.x+Math.sin(yaw)*Math.cos(pitch)*distance,focus.y+Math.sin(pitch)*distance,focus.z+Math.cos(yaw)*Math.cos(pitch)*distance);camera.lookAt(focus);
    renderer.render(scene,camera);
  });
  paint();
  return {update(state){
    const changed=!latest||latest.session!==state.session||latest.neural.sequence!==state.neural.sequence||latest.revision!==state.revision;
    latest=state;const data=state.neural;
    $('brain-status').textContent=state.running?'Canlı · simülasyon':data.sequence?'Duraklatıldı · son ölçüm':'Hazır · ilk adımı bekliyor';
    $('brain-active').textContent=data.active_neurons.toLocaleString('tr-TR');$('brain-spikes').textContent=data.window_spikes.toLocaleString('tr-TR');
    $('brain-time').textContent=`${data.window_ms} ms pencere · ${data.elapsed_ms} ms toplam simülasyon · adım ${data.sequence}`;
    $('brain-frame').max=String(data.frames.length);
    if(changed){frame=0;$('brain-frame').value='0';paint();}
  }};
}
