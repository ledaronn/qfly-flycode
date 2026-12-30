import * as THREE from './vendor/three.module.js';

export function createHabitat(container) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, .1, 100);
  const renderer = new THREE.WebGLRenderer({antialias:true, alpha:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.4;
  container.prepend(renderer.domElement);
  scene.add(new THREE.HemisphereLight(0xb3ddd9, 0x132832, 2.2));
  const key = new THREE.DirectionalLight(0xffeccb, 4);
  key.position.set(3,6,5); key.castShadow = true; key.shadow.mapSize.set(1024,1024);
  key.shadow.camera.left=-4; key.shadow.camera.right=4; key.shadow.camera.top=4; key.shadow.camera.bottom=-4;
  key.shadow.normalBias=.03; scene.add(key);
  const rim = new THREE.PointLight(0x70d9d0, 20, 10); rim.position.set(-3,3,-2); scene.add(rim);
  const rewardLight = new THREE.PointLight(0x8ae3bb, 0, 8); rewardLight.position.set(0,2,2); scene.add(rewardLight);
  const mat = (color, extras={}) => new THREE.MeshStandardMaterial({color,roughness:.52,metalness:.2,...extras});
  const shell = mat(0x64593f), dark = mat(0x222d27), bronze = mat(0x827047), eyeMat = mat(0xa42d2e,{roughness:.3,metalness:.25});
  function ellipsoid(parent, scale, position, material, segments=32) {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(1,segments,20), material);
    mesh.scale.set(...scale); mesh.position.set(...position); mesh.castShadow=true; parent.add(mesh); return mesh;
  }
  function rod(parent,a,b,radius,material) {
    const start=new THREE.Vector3(...a),end=new THREE.Vector3(...b);
    const mesh=new THREE.Mesh(new THREE.CylinderGeometry(radius*.7,radius,start.distanceTo(end),8),material);
    mesh.position.copy(start).add(end).multiplyScalar(.5);mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),end.sub(start).normalize());
    mesh.castShadow=true;parent.add(mesh);return mesh;
  }
  const platform = new THREE.Mesh(new THREE.CylinderGeometry(2.8,2.95,.18,80),mat(0x132b33,{roughness:.75}));
  platform.position.y=-.5;platform.receiveShadow=true;scene.add(platform);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(2.73,.013,8,100),mat(0x65aeaa,{emissive:0x284e49,emissiveIntensity:.5}));
  ring.rotation.x=Math.PI/2;ring.position.y=-.398;scene.add(ring);
  for(let i=0;i<36;i++){const a=i/36*Math.PI*2;rod(scene,[Math.sin(a)*2.58,-.395,Math.cos(a)*2.58],[Math.sin(a)*2.65,-.395,Math.cos(a)*2.65],.009,mat(0x385f65));}
  const fly=new THREE.Group();fly.position.set(0,.72,-.1);scene.add(fly);
  ellipsoid(fly,[.47,.43,.66],[0,0,0],shell);
  for(let i=0;i<5;i++)ellipsoid(fly,[.37-i*.048,.32-i*.038,.27],[0,-.045-i*.018,-.56-i*.22],i%2?dark:bronze);
  ellipsoid(fly,[.40,.36,.32],[0,.06,.71],dark);
  for(const side of [-1,1]) {
    ellipsoid(fly,[.235,.295,.24],[side*.275,.09,.86],eyeMat,24);
    for(let j=0;j<18;j++){const a=j*2.39996,y=(j/18-.5)*.44;ellipsoid(fly,[.021,.021,.015],[side*(.35+.07*Math.cos(a)),.1+y,1.01+.045*Math.sin(a)],mat(j%3?0xbf5150:0x76232b),6);}
    rod(fly,[side*.13,.21,.93],[side*.2,.32,1.18],.027,bronze);
    ellipsoid(fly,[.06,.035,.1],[side*.2,.32,1.18],dark,12);
    rod(fly,[side*.2,.33,1.18],[side*.27,.5,1.2],.008,dark);
  }
  ellipsoid(fly,[.09,.13,.15],[0,-.18,.98],bronze,16);
  const legs=[];
  for(const side of [-1,1])for(let i=0;i<3;i++) {
    const group=new THREE.Group();fly.add(group);legs.push({group,side,index:i});
    const z=.4-i*.43,kneeZ=z+(i===0?.45:i===2?-.35:0);
    rod(group,[side*.3,-.13,z],[side*.66,-.37,kneeZ],.035,dark);
    rod(group,[side*.66,-.37,kneeZ],[side*.85,-.85,kneeZ+.2],.025,bronze);
    rod(group,[side*.85,-.85,kneeZ+.2],[side*1.02,-.93,kneeZ+.28],.018,dark);
    ellipsoid(group,[.045,.045,.045],[side*.66,-.37,kneeZ],dark,12);
  }
  const wings=[];
  for(const side of [-1,1]) {
    const pivot=new THREE.Group();pivot.position.set(side*.22,.3,-.05);fly.add(pivot);wings.push({pivot,side});
    const membrane=new THREE.MeshPhysicalMaterial({color:0xc9e7dc,transparent:true,opacity:.43,roughness:.14,metalness:.15,side:THREE.DoubleSide,depthWrite:false});
    const wing=ellipsoid(pivot,[.49,.018,1.01],[side*.61,0,-.54],membrane);wing.rotation.y=-side*.53;wing.castShadow=false;
    for(let j=0;j<4;j++) {
      const path=new THREE.CatmullRomCurve3([new THREE.Vector3(0,.025,0),new THREE.Vector3(side*(.2+j*.12),.027,-.25),new THREE.Vector3(side*(.38+j*.2),.027,-1.05+j*.13)]);
      const vein=new THREE.Mesh(new THREE.TubeGeometry(path,12,.006,4,false),new THREE.MeshBasicMaterial({color:0x8caf9e,transparent:true,opacity:.4}));pivot.add(vein);
    }
  }
  // Schematic activity lights, not anatomical neuron coordinates.
  const lights=[];
  for(let i=0;i<8;i++) {
    const a=i/8*Math.PI*2;
    const m=mat(0x90edc4,{emissive:0x70dfae,emissiveIntensity:.3});
    lights.push(ellipsoid(fly,[.025,.025,.025],[Math.cos(a)*.22,.38,Math.sin(a)*.26+.06],m,12));
  }
  const keyboard=new THREE.Group();keyboard.position.set(0,-.28,1.18);scene.add(keyboard);
  const base=new THREE.Mesh(new THREE.BoxGeometry(1.75,.10,.73),mat(0x1d3b43));base.receiveShadow=true;keyboard.add(base);
  const keys=[];
  for(let i=0;i<8;i++) {
    const m=mat(0x35565e,{emissive:0x72d5bb,emissiveIntensity:.02});
    const keyMesh=new THREE.Mesh(new THREE.BoxGeometry(.34,.08,.25),m);
    keyMesh.position.set((i%4-1.5)*.4,.08,(Math.floor(i/4)-.5)*.31);keyboard.add(keyMesh);keys.push(keyMesh);
  }
  let yaw=.68,pitch=.53,distance=7.5,drag=null,lastState=null,pulse=0,token=-1,activity=Array(8).fill(0),reward=0;
  const canvas=renderer.domElement;
  canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{if(drag){yaw-=(e.clientX-drag.x)*.008;pitch=Math.min(1.15,Math.max(.15,pitch+(e.clientY-drag.y)*.006));drag={x:e.clientX,y:e.clientY};}});
  canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
  canvas.addEventListener('wheel',e=>{e.preventDefault();distance=Math.min(11,Math.max(4.6,distance+e.deltaY*.004));},{passive:false});
  let previous=performance.now();
  let visible=true,rendered=false;
  const resize=()=>{const w=container.clientWidth,h=container.clientHeight;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();rendered=false;};
  new ResizeObserver(resize).observe(container);resize();
  new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;}).observe(container);
  renderer.setAnimationLoop(time=>{
    if(rendered&&(!visible||document.hidden||time-previous<1000/30))return;
    rendered=true;
    const t=time/1000,dt=Math.min(.05,(time-previous)/1000);previous=time;
    pulse=Math.max(0,pulse-dt*.8);
    camera.position.set(Math.sin(yaw)*Math.cos(pitch)*distance,Math.sin(pitch)*distance,Math.cos(yaw)*Math.cos(pitch)*distance);camera.lookAt(0,.12,0);
    fly.position.y=.72+Math.sin(t*2)*.017;
    const energetic=activity.reduce((a,b)=>a+b,0)/8;
    for(const {pivot,side} of wings)pivot.rotation.z=side*(.10+Math.sin(t*(lastState?.running ? 36 : 5))*(lastState?.running ? .08+energetic*.18 : .025));
    for(const {group,side,index} of legs)group.rotation.x=index===0?Math.sin(t*16+side)*pulse*.08:Math.sin(t*2+index)*.009;
    keys.forEach((k,i)=>{k.material.emissiveIntensity=i===token ? .12+pulse*1.4 : .02;k.position.y=.08-(i===token?pulse*.025:0);});
    lights.forEach((l,i)=>{l.material.emissiveIntensity=.2+activity[i]*2+pulse*.2;l.scale.setScalar(1+activity[i]*.4);l.scale.multiplyScalar(.025);});
    rewardLight.color.set(reward>0?0x8ae3bb:0xf38e83);rewardLight.intensity=(lastState?.phase==='success'||lastState?.phase==='failure')?pulse*7:0;
    renderer.render(scene,camera);
  });
  return {update(state){if(state.revision!==lastState?.revision){pulse=state.token?1:0;token=state.actions.indexOf(state.token);reward=state.result?.reward||0;}activity=state.activity;lastState=state;},renderer};
}
