"""Local web UI: drop a .jcd/.igs/.stl/.obj/.3dm, preview it in three.js, download the .3dm. Stdlib server."""
from __future__ import annotations

import json
import os
from collections import Counter
import numpy as np
import tempfile
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import iges, jcd, mesh_io, nurbscut, preview3dm, scan, solid, writer

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
MIME = {".js": "text/javascript", ".py": "text/x-python; charset=utf-8", ".wasm": "application/wasm", ".css": "text/css"}

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>JCD / IGES to 3DM</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<script type="importmap">{"imports":{"three":"/static/three.module.js"}}</script>
<style>
*{box-sizing:border-box}
body{font-family:system-ui,"Segoe UI",sans-serif;margin:0;color:#1d1f23;background:#f3f4f6}
header{background:#111;color:#fff;padding:14px 22px;font-weight:700;font-size:18px}
header small{font-weight:400;color:#aaa;font-size:13px;margin-left:10px}
main{display:grid;grid-template-columns:330px minmax(0,1fr);gap:20px;padding:20px 22px;align-items:start}
@media(max-width:900px){main{grid-template-columns:1fr}}
.card{background:#fff;border-radius:14px;box-shadow:0 1px 2px #0001,0 0 0 1px #e3e6ea}
#side{padding:18px;display:flex;flex-direction:column;gap:14px}
#side h4{margin:0 0 6px;font-size:14px}
#drop{border:2px dashed #b9bec6;border-radius:10px;padding:22px 12px;text-align:center;cursor:pointer;font-size:14px;color:#555}
#drop.over,#drop:hover{background:#eef6ff;border-color:#2b7cff}
#drop b{display:block;color:#1d1f23;margin-bottom:4px;word-break:break-all}
#drop b:empty{display:none}
select{width:100%;padding:8px;border:1px solid #b9bec6;border-radius:8px;font:inherit}
[hidden]{display:none!important}
.big{display:block;width:100%;padding:12px;border:0;border-radius:10px;font:inherit;font-size:16px;text-align:center;text-decoration:none;cursor:pointer;color:#fff;background:#2b7cff}
.big:disabled{background:#8b8f96;cursor:default}
a.big{background:#1a7f37}
#prog{height:8px;border-radius:4px;background:#e3e6ea;overflow:hidden}
#prog i{display:block;height:100%;width:0;background:#2b7cff;transition:width .3s}
#ptxt{font-size:13px;color:#555}#ptxt:empty{display:none}
#out{white-space:pre-wrap;font-size:13px;color:#444;line-height:1.45}#out:empty{display:none}
#out.err{color:#b00020}
.note{color:#777;font-size:12.5px;line-height:1.45}
#tb{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:0 0 12px;font-size:13px}
#tb button{padding:8px 14px;border:0;background:#7b8087;color:#fff;border-radius:8px;cursor:pointer;font:inherit;font-size:14px}
#tb button:hover{background:#5d6268}
#tb button[data-z]{font-weight:700;width:38px;padding:8px 0}
#src button.on{background:#2b7cff}
#bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#tb label{display:inline-flex;gap:5px;align-items:center;color:#444}
#src{display:flex;gap:8px;margin-left:auto}
#viewer{position:relative;height:calc(100vh - 150px);min-height:460px;display:flex;gap:20px}
#viewer.stack{flex-direction:column;gap:14px;height:calc(100vh - 110px);min-height:640px}
#viewer.stack .pane{min-height:0}
#viewer canvas{position:absolute;left:0;top:0;width:100%;height:100%}
.pane{position:relative;flex:1;display:flex;flex-direction:column;border-radius:14px;box-shadow:0 1px 2px #0001,0 0 0 1px #e3e6ea;pointer-events:none;min-width:0}
.ph{padding:13px 20px;font-weight:700;font-size:17px;background:#fff;border-radius:14px 14px 0 0;border-bottom:1px solid #e6e8ec}
.ph small{font-weight:400;color:#777;font-size:13px;margin-left:8px}
.pb{flex:1;position:relative}
.ps{padding:10px 20px;font-size:12.5px;color:#555;background:#fff;border-radius:0 0 14px 14px;border-top:1px solid #e6e8ec;min-height:38px}
.phd{position:absolute;inset:0;background:#fff;display:flex;align-items:center;justify-content:center;color:#9a9ea5;font-size:16px;text-align:center;padding:0 20px}
#cmpwrap{margin-top:20px;padding:16px 20px}#cmpwrap h3{margin:0 0 10px;font-size:16px}
#cmp{border-collapse:collapse;font-size:13px;width:100%}
#cmp th,#cmp td{padding:7px 12px;border-bottom:1px solid #e6e8ec;text-align:right}
#cmp th:first-child,#cmp td:first-child{text-align:left;color:#555}
#cmp th{background:#f3f4f6}#cmp td.bad{color:#b00020;font-weight:600}#cmp td.ok{color:#1a7f37}
#warn{margin-bottom:10px;padding:8px 12px;border-radius:8px;font-size:13px}
#warn.w{background:#fff4e5;color:#8a4b00}#warn.g{background:#e8f6ec;color:#1a7f37}#warn:empty{display:none}
</style></head><body>
<header>JewelCAD to Rhino<small>.jcd / .igs / .stl / .obj &rarr; .3dm</small></header>
<main>
<div id="side" class="card">
<div><h4>File</h4><div id="drop"><b id="fname"></b><span>Drop a .jcd / .igs / .stl / .obj / .3dm file here, or click to choose</span><input id="f" type="file" accept=".jcd,.igs,.iges,.stl,.obj,.3dm" hidden></div></div>
<div id="selwrap" hidden><h4>Part</h4><select id="sel"></select></div>
<button id="cv" class="big" disabled>Convert to .3dm</button>
<a id="dl" class="big" hidden></a>
<div id="nrb" class="note" hidden><b>NURBS polysurfaces.</b> The download holds the cut design as closed NURBS
polysurfaces on the layer &ldquo;NURBS result&rdquo; (made here, Rhino is not needed). The same shape as a mesh is on the
hidden layer &ldquo;Cut result&rdquo;, the uncut shapes on the hidden layers &ldquo;Metal&rdquo; and &ldquo;Cutters&rdquo;.</div>
<div id="prog" hidden><i></i></div><div id="ptxt"></div>
<div id="out"></div>
<div class="note">Files stay on your computer.<br>Left-drag rotates, right-drag pans, wheel or + / &minus; zooms. Both views move together. Z is up, as in Rhino.</div>
</div>
<div>
<div id="tb"><span id="bar"><button data-v="fit">Fit all</button><button data-z="0.7" title="Zoom in">+</button><button data-z="1.43" title="Zoom out">&minus;</button><button data-v="iso">Iso</button><button data-v="top">Top</button><button data-v="front">Front</button><button data-v="right">Right</button>
<span id="lay"></span><label>Display <select id="dsp"><option value="std">Standard</option><option value="rs">Rhino Shaded</option><option value="rw">Rhino Wireframe</option></select></label><label><input type="checkbox" id="wire"> Wireframe</label><label><input type="checkbox" id="grid" checked> Grid</label></span>
<span id="src" style="display:none"><button data-s="cmp">Compare</button><button data-s="orig">Original only</button><button data-s="result">Result only</button></span></div>
<div id="viewer">
<div class="pane" id="pL"><div class="ph">Original<small id="nL"></small></div><div class="pb"><div id="phL" class="phd">Choose a file to preview it</div></div><div class="ps" id="sL"></div></div>
<div class="pane" id="pR"><div class="ph">Result<small>.3dm</small></div><div class="pb"><div id="ph2" class="phd">The converted result appears here</div></div><div class="ps" id="sR"></div></div></div>
<div id="cmpwrap" class="card" hidden><h3>Original vs result</h3><div id="warn"></div><table id="cmp"></table></div>
</div>
</main>
<script type="module">
import * as THREE from 'three';
import {OrbitControls} from '/static/OrbitControls.js';
import {RoomEnvironment} from '/static/RoomEnvironment.js';
const $=id=>document.getElementById(id);
const drop=$('drop'),f=$('f'),out=$('out'),sel=$('sel'),host=$('viewer');
// ---- viewer
const renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.25;
host.prepend(renderer.domElement);
const scene=new THREE.Scene();scene.background=new THREE.Color(0xffffff);
scene.environment=new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(),0.04).texture;
const camera=new THREE.PerspectiveCamera(35,1,0.01,100000);camera.up.set(0,0,1);
const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;
let lastView=null,moved=false,fitSize='';controls.addEventListener('start',()=>{moved=true});
const key=new THREE.DirectionalLight(0xffffff,1.6);scene.add(key);
const hemi=new THREE.HemisphereLight(0xffffff,0xb0b0bb,0.9);scene.add(hemi);
const model=new THREE.Group();scene.add(model);
let gridObj=null,box=new THREE.Box3(),bsph=new THREE.Sphere(),cache={};
function resize(){const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;renderer.setSize(w,h,false)}
const fitAspect=()=>{const r=(active[0]?active[0].pane:$('pR')).querySelector('.pb').getBoundingClientRect();if(r.height>1){camera.aspect=r.width/r.height;camera.updateProjectionMatrix()}};
new ResizeObserver(resize).observe(host);resize();
let which='cmp',active=[];   // active=[{e:entry,pane:el,stat:el}] (1 or 2 panes)
(function loop(){
  requestAnimationFrame(loop);controls.update();key.position.copy(camera.position);
  const hr=host.getBoundingClientRect();
  renderer.setScissorTest(false);renderer.setClearColor(0xf3f4f6,1);renderer.clear();renderer.setClearColor(0xffffff,1);renderer.setScissorTest(true);
  for(const a of active){
    const r=a.pane.querySelector('.pb').getBoundingClientRect();
    const x=r.left-hr.left,y=hr.bottom-r.bottom,w=r.width,h=r.height;
    if(w<2||h<2)continue;
    if(a===active[0]&&lastView&&!moved&&fitSize!==(w|0)+'x'+(h|0)){   // pane changed size and the user has not moved the view: fit again
      fitSize=(w|0)+'x'+(h|0);camera.aspect=w/h;camera.updateProjectionMatrix();view(lastView);moved=false}
    const asp=w/h;if(Math.abs(camera.aspect-asp)>1e-6){camera.aspect=asp;camera.updateProjectionMatrix()}
    for(const b of active)b.e.grp.visible=b===a;
    renderer.setViewport(x,y,w,h);renderer.setScissor(x,y,w,h);renderer.render(scene,camera);
  }
  for(const b of active)b.e.grp.visible=true;
})();
function clearModel(){
  for(const o of [...model.children])model.remove(o);
  if(gridObj){scene.remove(gridObj);gridObj=null}
}
const t0=new THREE.Vector3();
function view(name){
  lastView=name;moved=false;
  const bs=box.getSize(new THREE.Vector3());   // 'best': look down the short side so a wide, flat design fills the pane
  const d={best:bs.x>=bs.y?[0.25,-0.8,1]:[0.8,-0.25,1],iso:[1,-1,0.8],top:[0,-0.001,1],front:[0,-1,0],right:[1,0,0]}[name];
  const c=bsph.center,r=Math.max(bsph.radius,1e-6);
  const dir=new THREE.Vector3(...(d||[1,-1,0.8])).normalize();
  let dist=r/Math.sin(THREE.MathUtils.degToRad(camera.fov/2));
  const corners=[];   // fit to the model itself (a sample of its points), not to its box: the box corners are often empty
  for(const a of active)for(const q of a.e.fit)corners.push(q);
  if(!corners.length)for(const x of [box.min.x,box.max.x])for(const y of [box.min.y,box.max.y])for(const z of [box.min.z,box.max.z])corners.push(new THREE.Vector3(x,y,z));
  for(let k=0;k<5;k++){   // tight fit: project the box corners and rescale the distance
    camera.position.copy(c).addScaledVector(dir,dist);camera.near=dist/1000;camera.far=dist*20;camera.lookAt(c);
    camera.updateProjectionMatrix();camera.updateMatrixWorld();
    let m=1e-6;for(const q of corners){const p=t0.copy(q).project(camera);m=Math.max(m,Math.abs(p.x),Math.abs(p.y))}
    dist*=m/0.94;
  }
  camera.position.copy(c).addScaledVector(dir,dist);controls.target.copy(c);
  camera.near=dist/1000;camera.far=dist*20;camera.updateProjectionMatrix();controls.update();
}
document.querySelectorAll('#bar button[data-v]').forEach(b=>b.onclick=()=>view(b.dataset.v==='fit'?'best':b.dataset.v));
document.querySelectorAll('#bar button[data-z]').forEach(b=>b.onclick=()=>{   // dolly toward / away from the orbit target
  const f=+b.dataset.z,d=camera.position.clone().sub(controls.target).multiplyScalar(f);
  camera.position.copy(controls.target).add(d);controls.update();
});
// Display modes that imitate Rhino's viewport: Shaded = grey matte surfaces with black edges on a grey
// background, Wireframe = the edges / curves plus the isocurves of NURBS faces.
const rhinoBg=new THREE.Color(0xaab3bd),stdBg=new THREE.Color(0xffffff),stdEnv=scene.environment;
function applyDisplay(e){
  const d=$('dsp').value;
  for(const m of e.mats){
    const std=m.userData.std;
    if(d==='rs'){m.color.set(0xd2d2d2);m.metalness=0;m.roughness=0.85;m.polygonOffset=true;m.polygonOffsetFactor=1;m.polygonOffsetUnits=1}
    else{m.color.set(std[0]);m.metalness=std[1];m.roughness=std[2];m.polygonOffset=false}
    m.colorWrite=d!=='rw';m.depthWrite=d!=='rw';m.needsUpdate=true;
  }
  for(const l of e.lines)l.color.set(d==='std'?l.userData.std:0x000000);
  // a mesh with no curves of its own (an STL / mesh result) gets its sharp edges outlined, as Rhino shows them
  const f=e.grp.children.find(o=>o.userData.feat);if(f)f.visible=d!=='std'&&!e.ns;
  const iso=e.grp.children.find(o=>o.userData.iso);if(iso)iso.visible=d==='rw';
}
function setDisplay(){
  const d=$('dsp').value,rh=d!=='std';
  scene.background=rh?rhinoBg:stdBg;scene.environment=rh?null:stdEnv;
  renderer.toneMapping=rh?THREE.NoToneMapping:THREE.ACESFilmicToneMapping;
  hemi.intensity=rh?1.4:0.9;key.intensity=rh?1.2:1.6;
  for(const k in cache)applyDisplay(cache[k]);
}
$('dsp').onchange=setDisplay;
$('wire').onchange=e=>{for(const k in cache)for(const m of cache[k].mats)m.wireframe=e.target.checked};
$('grid').onchange=e=>{if(gridObj)gridObj.visible=e.target.checked};
let converted=false,uid=null;
function syncSrc(c){
  $('src').style.display=c.orig&&converted?'':'none';$('cv').hidden=converted;$('dl').hidden=!converted;$('nrb').hidden=!(converted&&c.nurbs);
  $('src').querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.s===which));
}
async function load(c,src){   // -> entry {grp,box,mats,nv,nf,ns,np,info}, cached
  const k=c.id+src;if(cache[k])return cache[k];
  const r=await fetch('/geom?id='+c.id+(src==='orig'?'&src=orig':''));if(!r.ok)throw new Error('preview failed');
  const info=JSON.parse(decodeURIComponent(r.headers.get('X-Info')||'%7B%7D'));
  const buf=await r.arrayBuffer(),[nv,nf,ns,np]=new Uint32Array(buf,0,4);
  let o=16;const V=new Float32Array(buf,o,nv*3);o+=nv*12;
  const F=new Uint32Array(buf,o,nf*3);o+=nf*12;const S=new Uint32Array(buf,o,ns*2);o+=ns*8;const P=new Float32Array(buf,o,np*3);o+=np*12;
  const ni=buf.byteLength>=o+4?new Uint32Array(buf,o,1)[0]:0,I=ni?new Uint32Array(buf,o+4,ni*2):null;
  const grp=new THREE.Group(),mats=[],lines=[],pos=new THREE.BufferAttribute(V,3);
  const layers={};let feat=null;
  if(nf){
    const g=new THREE.BufferGeometry();g.setAttribute('position',pos);g.setIndex(new THREE.BufferAttribute(F,1));g.computeVertexNormals();
    {const fm=new THREE.LineBasicMaterial({color:0x000000});feat=new THREE.LineSegments(new THREE.EdgesGeometry(g,25),fm);feat.visible=false;feat.userData.feat=true;grp.add(feat)}
    const mk=(color,metal)=>{const m=new THREE.MeshStandardMaterial({color,metalness:metal?0.45:0.1,roughness:metal?0.42:0.6,side:THREE.DoubleSide,wireframe:$('wire').checked});m.userData.std=[color,metal?0.45:0.1,metal?0.42:0.6];mats.push(m);return m};
    const gs=info.groups||[];
    if(gs.length>1){
      const arr=gs.map((q,i)=>{g.addGroup(q.start*3,q.count*3,i);const metal=q.name==='Metal'||q.name==='Cut result';const m=mk(metal?0xe9c766:q.color,metal);m.visible=layerVis[q.name]!==false;layers[q.name]=m;return m});
      grp.add(new THREE.Mesh(g,arr));
    }else grp.add(new THREE.Mesh(g,mk(0xe9c766,true)));
  }
  if(ns){
    const g=new THREE.BufferGeometry();g.setAttribute('position',pos);g.setIndex(new THREE.BufferAttribute(S,1));
    const lm=new THREE.LineBasicMaterial({color:nf?0x6b4a00:0xb8860b});lm.userData.std=lm.color.getHex();lines.push(lm);grp.add(new THREE.LineSegments(g,lm));
  }
  if(ni){   // isocurves of the NURBS faces: only the Rhino Wireframe display shows them
    const g=new THREE.BufferGeometry();g.setAttribute('position',pos);g.setIndex(new THREE.BufferAttribute(I,1));
    const im=new THREE.LineSegments(g,new THREE.LineBasicMaterial({color:0x000000}));im.visible=false;im.userData.iso=true;grp.add(im);
  }
  if(np){
    const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(P,3));
    grp.add(new THREE.Points(g,new THREE.PointsMaterial({color:0x2b7cff,size:4,sizeAttenuation:false})));
  }
  const bx=new THREE.Box3(),t=new THREE.Vector3();
  for(let i=0;i<nv;i++)bx.expandByPoint(t.fromBufferAttribute(pos,i));
  for(let i=0;i<np;i++)bx.expandByPoint(t.set(P[i*3],P[i*3+1],P[i*3+2]));
  const fit=[],step=Math.max(1,Math.floor(nv/4000));for(let i=0;i<nv;i+=step)fit.push(new THREE.Vector3().fromBufferAttribute(pos,i));
  const ent=cache[k]={grp,box:bx,mats,lines,nv,nf,ns,np,info,layers,fit};applyDisplay(ent);return ent;
}
const stat=(e,sz)=>sz.x.toFixed(2)+' x '+sz.y.toFixed(2)+' x '+sz.z.toFixed(2)+' | '+e.nf.toLocaleString()+' tris'+(e.ns?' | '+e.ns.toLocaleString()+' segs':'')+(e.np?' | '+e.np+' pts':'');
const layerVis={Cutters:false};   // cutters start hidden so the view shows the metal only
function layerUI(){   // one checkbox per layer found in the views on screen
  const names=[...new Set(active.flatMap(a=>Object.keys(a.e.layers)))],el=$('lay');
  el.innerHTML='';
  for(const n of names){
    const l=document.createElement('label'),c=document.createElement('input');
    c.type='checkbox';c.checked=layerVis[n]!==false;
    c.onchange=()=>{layerVis[n]=c.checked;for(const k in cache){const m=cache[k].layers[n];if(m)m.visible=c.checked}};
    l.append(c,' '+n);l.style.marginRight='6px';el.append(l);
  }
}
function table(L,R){
  const sz=e=>e.box.getSize(new THREE.Vector3()),a=sz(L),b=sz(R),diag=Math.max(a.length(),1e-9);
  const rows=[['Size X',a.x,b.x,'d'],['Size Y',a.y,b.y,'d'],['Size Z',a.z,b.z,'d'],
    ['Triangles',L.nf,R.nf],['Curve segments',L.ns,R.ns],['Points',L.np,R.np],['Vertices',L.nv,R.nv]];
  const fmt=(v,d)=>d?v.toFixed(3):v.toLocaleString();
  let bad=false,h='<tr><th></th><th>Original</th><th>Result</th><th>Difference</th></tr>';
  for(const [n,x,y,d] of rows){
    const df=y-x,pct=x?df/x*100:(y?100:0);
    const off=d&&Math.abs(df)>0.005*diag;if(off)bad=true;
    h+='<tr><td>'+n+'</td><td>'+fmt(x,d)+'</td><td>'+fmt(y,d)+'</td><td class="'+(d?(off?'bad':'ok'):'')+'">'+
      (df===0?'same':(df>0?'+':'')+fmt(df,d)+(x?' ('+(pct>0?'+':'')+pct.toFixed(1)+'%)':''))+'</td></tr>';
  }
  $('cmp').innerHTML=h;
  const w=$('warn');
  w.className=bad?'w':'g';
  w.textContent=bad?'Bounding box changed by more than 0.5% of the model size. Check the conversion.'
    :'Bounding box matches. Triangle and segment counts can differ legitimately (the original preview uses a coarser tessellation than the .3dm).';
}
async function show(c){
  if(!c.orig)which='result';syncSrc(c);
  $('sL').textContent=$('sR').textContent='loading preview...';
  let R=null,L=null;
  try{if(converted)R=await load(c,'result');if(c.orig)L=await load(c,'orig')}
  catch(e){$('sR').textContent='preview failed';return}
  $('phL').hidden=true;$('ph2').hidden=converted;$('ph2').textContent='Press \u201cConvert to .3dm\u201d to see the result here';if(!converted)$('sR').textContent='';
  clearModel();
  const showL=!!L&&(!converted||which!=='result'),showR=converted?which!=='orig':true;
  active=[];box.makeEmpty();
  $('pL').hidden=!showL;$('pR').hidden=!showR;
  if(showL){model.add(L.grp);active.push({e:L,pane:$('pL')});box.union(L.box);$('sL').textContent=stat(L,L.box.getSize(new THREE.Vector3()))}
  if(converted&&showR){model.add(R.grp);active.push({e:R,pane:$('pR')});box.union(R.box);$('sR').textContent=stat(R,R.box.getSize(new THREE.Vector3()))}
  $('pR').querySelector('.ph').firstChild.textContent=c.orig?'Result':'Result';
  layerUI();
  box.getBoundingSphere(bsph);
  const sz=box.getSize(new THREE.Vector3());
  // a wide, flat design is drawn larger with the two views one above the other
  host.classList.toggle('stack',active.length>1&&Math.max(sz.x,sz.y)>1.5*Math.min(sz.x,sz.y)&&Math.max(sz.x,sz.y)>2*sz.z);resize();
  gridObj=new THREE.GridHelper(Math.ceil(Math.max(sz.x,sz.y)*1.6/10)*10||10,Math.max(4,Math.round(Math.max(sz.x,sz.y)*1.6/10)),0xc4c4c4,0xe4e4e4);
  gridObj.rotation.x=Math.PI/2;gridObj.position.set(bsph.center.x,bsph.center.y,box.min.z);gridObj.visible=$('grid').checked;scene.add(gridObj);
  await new Promise(r=>requestAnimationFrame(r));fitAspect();view('best');
  document.getElementById('nt')?.remove();
  $('cmpwrap').hidden=!(converted&&L&&R);
  if(converted&&L&&R)table(L,R);
  if(!converted)return;
  const nt=(R.info.notes||[]).join('; ');
  const a2=$('dl');a2.textContent='Download '+c.name;a2.hidden=false;
  a2.href='/download?id='+c.id+'&name='+encodeURIComponent(c.name);
  if(nt){const d=document.createElement('div');d.id='nt';d.textContent='• '+nt;out.append(d)}
}
// ---- upload
drop.onclick=()=>f.click();
drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};
drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');go(e.dataTransfer.files[0])};
f.onchange=()=>go(f.files[0]);
let cands=[];
async function post(url,body){
  const r=await fetch(url,{method:'POST',body});const j=await r.json();
  if(!r.ok)throw new Error(j.error);return j;
}
const lines=t=>t.replace(/ Note: /g,'\\n• ');   // one note per line
function track(){   // poll the server's progress for one job; returns [job id, stop()]
  const job=Math.random().toString(36).slice(2)+Date.now().toString(36),p=$('prog'),bar=p.firstChild,t=$('ptxt');
  p.hidden=false;bar.style.width='3%';
  const id=setInterval(async()=>{
    try{const j=await (await fetch('/progress?job='+job)).json();if(j.text){bar.style.width=j.pct+'%';t.textContent=j.text}}catch(e){}
  },300);
  return [job,()=>{clearInterval(id);p.hidden=true;t.textContent=''}];
}
function reset(msg){
  active=[];clearModel();cache={};
  $('phL').hidden=false;$('phL').textContent=msg;$('ph2').hidden=false;$('ph2').textContent='The converted result appears here';
  $('pL').hidden=$('pR').hidden=false;$('sL').textContent=$('sR').textContent='';
  $('cmpwrap').hidden=true;$('dl').hidden=true;$('src').style.display='none';$('lay').innerHTML='';
  $('cv').hidden=false;$('cv').disabled=true;$('cv').textContent='Convert to .3dm';
}
async function go(file){
  if(!file)return;
  out.className='';out.textContent='';$('fname').textContent=file.name;$('nL').textContent=file.name;
  reset('Reading '+file.name+' \u2026');
  const [job,stop]=track();
  try{
    const j=await post('/upload?name='+encodeURIComponent(file.name)+'&job='+job,file);
    out.textContent=lines(j.log);cands=j.candidates;uid=j.uid;converted=j.converted;
    which='cmp';
    sel.innerHTML='';cands.forEach((c,i)=>sel.add(new Option(c.note,i)));
    $('selwrap').hidden=cands.length<2;
    $('cv').disabled=false;
    resize();
    await show(cands[0]);
  }catch(e){out.className='err';out.textContent='Error: '+e.message;$('phL').textContent='Choose a file to preview it'}
  stop();
}
$('cv').onclick=async()=>{
  const b=$('cv');b.disabled=true;b.textContent='Converting\u2026';
  const [job,stop]=track();
  try{
    const j=await post('/convert?uid='+uid+'&job='+job,'');
    out.className='';out.textContent=out.textContent+'\\n• '+j.log;cands=j.candidates;converted=true;which='cmp';
    $('ptxt').textContent='Loading the result preview';
    await show(cands[+sel.value]);
  }catch(e){out.className='err';out.textContent='Error: '+e.message;b.disabled=false}
  stop();
  b.textContent='Convert to .3dm';
};
sel.onchange=()=>show(cands[+sel.value]);
$('src').querySelectorAll('button').forEach(b=>b.onclick=()=>{which=b.dataset.s;show(cands[+sel.value])});
window.__go=go;window.__cam=camera;
</script></body></html>"""


def _pack_orig(v, f=None, lines=None):
    """Pack the as-read source geometry for the viewer (same layout as the result preview)."""
    v = np.asarray(v, "<f4").reshape(-1, 3)
    f = np.zeros((0, 3), "<u4") if f is None else np.asarray(f, "<u4").reshape(-1, 3)
    segs = [np.stack([np.arange(n - 1) + s, np.arange(n - 1) + s + 1], 1) for s, n in (lines or []) if n > 1]
    sg = np.vstack(segs).astype("<u4") if segs else np.zeros((0, 2), "<u4")
    return preview3dm.pack(dict(verts=v, faces=f, segs=sg, points=np.zeros((0, 3), "<f4")))


def _hex(name):
    r, g, b = iges.LAYER_COLORS.get(name, (150, 150, 150, 255))[:3]
    return (r << 16) | (g << 8) | b


def _orig_model(model):
    """Packed preview of a parsed model, plus face groups per layer when the model has layers."""
    if model.cut_mesh is not None:  # show the finished shape, as JewelCAD draws it
        v, f = preview3dm.crease_split(*solid.merged(model.cut_mesh))
        gems = [(x[2], x[3]) for x in model.extra if x[0] == "Stones"]
        if not gems:
            return _pack_orig(v, f), "{}"
        gv, gf = preview3dm.crease_split(*solid.merged(gems), cos_limit=0.999)  # every facet flat
        groups = [{"name": "Metal", "start": 0, "count": len(f), "color": _hex("Metal")},
                  {"name": "Stones", "start": len(f), "count": len(gf), "color": _hex("Stones")}]
        return (_pack_orig(np.vstack([v, gv]), np.vstack([f, np.asarray(gf) + len(v)])),
                quote(json.dumps({"groups": groups})))
    if len(model.layers) != len(model.items) or len(set(model.layers)) < 2:
        return _pack_orig(*iges.preview(model)), "{}"
    V, F, L, groups, nv, nf = [], [], [], [], 0, 0
    for name in dict.fromkeys(model.layers):
        sub = iges.Model(items=[it for it, ln in zip(model.items, model.layers) if ln == name])
        v, f, lines = iges.preview(sub, max_tris=max(2000, int(90000 * len(sub.items) / len(model.items))))
        V.append(v)
        F.append(np.asarray(f, np.int64).reshape(-1, 3) + nv)
        L += [[s0 + nv, n] for s0, n in lines]
        groups.append({"name": name, "start": nf, "count": len(f), "color": _hex(name)})
        nv += len(v)
        nf += len(f)
    return _pack_orig(np.vstack(V), np.vstack(F), L), quote(json.dumps({"groups": groups}))


def _blob(path):
    with open(path, "rb") as fh:
        return fh.read()


class Handler(BaseHTTPRequestHandler):
    results: dict[str, bytes] = {}  # id -> .3dm bytes
    progress: dict[str, dict] = {}  # job id -> {text, pct}, polled by the page
    uploads: dict[str, dict] = {}  # uid -> parsed source, waiting for Convert
    origs: dict[str, tuple[bytes, str]] = {}  # id -> (packed geometry of the uploaded file as read, info)
    geoms: dict[str, tuple[bytes, str]] = {}  # id -> (packed geometry, info header)

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _err(self, msg, code=400):
        self._send(code, json.dumps({"error": msg}))

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8", {"Cache-Control": "no-store"})
        if u.path.startswith("/static/"):
            fn = os.path.join(STATIC, os.path.basename(u.path))
            if not os.path.isfile(fn):
                return self._send(404, "not found", "text/plain")
            return self._send(200, _blob(fn), MIME.get(os.path.splitext(fn)[1], "application/octet-stream"),
                              {"Cache-Control": "max-age=3600"})
        if u.path == "/progress":
            return self._send(200, json.dumps(self.progress.get(q.get("job", [""])[0], {})), extra={"Cache-Control": "no-store"})
        rid = q.get("id", [""])[0]
        if u.path == "/download":
            data = self.results.get(rid)
            if data is None:
                return self._send(404, "gone", "text/plain")
            name = os.path.basename(q.get("name", ["out.3dm"])[0])
            return self._send(200, data, "application/octet-stream",
                              {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})
        if u.path == "/geom" and q.get("src", [""])[0] == "orig":
            if rid not in self.origs:
                return self._send(404, "gone", "text/plain")
            body, info = self.origs[rid]
            return self._send(200, body, "application/octet-stream", {"X-Info": info})
        if u.path == "/geom":
            data = self.results.get(rid)
            if data is None:
                return self._send(404, "gone", "text/plain")
            if rid not in self.geoms:
                try:
                    with tempfile.TemporaryDirectory() as td:
                        p = os.path.join(td, "m.3dm")
                        with open(p, "wb") as fh:
                            fh.write(data)
                        g = preview3dm.geometry_from_3dm(p)
                except Exception as e:
                    return self._err(f"preview failed: {e}", 500)
                for gr in g["groups"]:
                    gr["color"] = _hex(gr["name"])
                info = json.dumps({"notes": g["notes"], "counts": g["counts"], "groups": g["groups"]})
                self.geoms[rid] = (preview3dm.pack(g), quote(info))
            body, info = self.geoms[rid]
            return self._send(200, body, "application/octet-stream", {"X-Info": info})
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/upload":
            return self._upload(q)
        if u.path == "/convert":
            return self._convert(q)
        self._send(404, "not found", "text/plain")

    def _prog(self, q, text=None, pct=0):
        job = q.get("job", [""])[0]
        if not job:
            return
        if text is None:
            self.progress.pop(job, None)
        else:
            self.progress[job] = {"text": text, "pct": int(pct)}

    def _cands(self, up):
        return [{"id": p["id"], "name": p["nm"] + ".3dm", "note": p["note"], "orig": p["id"] in self.origs,
                 "nurbs": bool(getattr(p.get("model"), "paths", None))} for p in up["parts"]]

    def _upload(self, q):
        """Read the file and build the original-geometry preview. No conversion yet."""
        name = os.path.basename(q.get("name", ["upload"])[0])
        stem, ext = os.path.splitext(name)
        ext = ext.lower()
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        parts, converted = [], False
        self._prog(q, "Reading " + name, 5)

        def part(nm, note, orig, **kw):
            rid = uuid.uuid4().hex
            if orig is not None:
                self.origs[rid] = orig if isinstance(orig, tuple) else (orig, quote("{}"))
            parts.append(dict(id=rid, nm=nm, note=note, **kw))
            return rid

        try:
            with tempfile.TemporaryDirectory() as td:
                src = os.path.join(td, "in" + ext)
                with open(src, "wb") as fh:
                    fh.write(data)
                scene = jcd.read_jcd(data) if ext == ".jcd" else None
                if scene is not None:  # structured read: exact NURBS surfaces
                    solid.apply(scene, progress=lambda i, n: self._prog(
                        q, f"Cutting stone seats and grooves: piece {i + 1} of {n}", 10 + 78 * i / n))
                    self._prog(q, "Building the preview", 92)
                    what = f"{len(scene.items)} NURBS surfaces"
                    nl = Counter(scene.layers)
                    if len(nl) > 1:
                        what += " (" + ", ".join(f"{n} {k}" for k, n in nl.items()) + ")"
                    part(stem, what, _orig_model(scene), kind="iges", model=scene)
                    log = "Read " + what + " from the .jcd." + "".join(" Note: " + n + "." for n in scene.notes)
                elif ext == ".jcd":
                    rep = scan.analyze(data)
                    if not rep.meshes and not rep.curves:
                        return self._err("No mesh-like data found in this .jcd (unknown compression/encryption?). "
                                         "Export STL/OBJ from JewelCAD (File > Export) and drop that instead.")
                    has_faces = any(m.faces is not None for m in rep.meshes)
                    if rep.curves:
                        cv, lines, o = [], [], 0
                        for _, c in rep.curves:
                            cv.append(np.asarray(c, float).reshape(-1, 3))
                            lines.append([o, len(c)])
                            o += len(c)
                        part(stem, f"wireframe: {len(rep.curves)} curves (no surfaces decoded)",
                             _pack_orig(np.vstack(cv), lines=lines), kind="curves", curves=rep.curves)
                    if has_faces or not rep.curves:
                        for k, m in enumerate(rep.meshes[:6]):
                            part(f"{stem}_{k}", m.note,
                                 _pack_orig(m.vertices) if m.faces is None else _pack_orig(m.vertices, m.faces),
                                 kind="mesh", v=m.vertices, f=m.faces)
                    log = f"Read {len(rep.curves)} curves." if rep.curves else "Scanned for meshes."
                    log += " The .jcd reader is heuristic; check the preview."
                elif ext in (".igs", ".iges"):
                    model = iges.read_iges(src)
                    if not model.items:
                        return self._err("No supported geometry in this IGES file. Skipped entity types: "
                                         + str(dict(model.skipped)))
                    what = ", ".join(f"{n} x {iges.NAMES.get(k, k)}" for k, n in model.counts.items())
                    part(stem, what, _pack_orig(*iges.preview(model)), kind="iges", model=model)
                    log = "Found: " + what + "."
                    if model.skipped:
                        log += " Skipped (unsupported): " + ", ".join(f"{n} x type {k}" for k, n in model.skipped.items()) + "."
                    log += "".join(" Note: " + n + "." for n in sorted(set(model.notes)))
                elif ext in (".stl", ".obj"):
                    v, f = (mesh_io.read_stl if ext == ".stl" else mesh_io.read_obj)(src)
                    part(stem, f"{len(v)} verts, {len(f)} tris", _pack_orig(v, f), kind="mesh", v=v, f=f)
                    log = f"Read {len(v)} vertices, {len(f)} triangles."
                elif ext == ".3dm":
                    g = preview3dm.geometry_from_3dm(src)  # validates the file
                    rid = part(stem, "as uploaded", None, kind="3dm")
                    self.results[rid] = data
                    converted = True
                    log = ("Opened .3dm: " + ", ".join(f"{n} x {k}" for k, n in g["counts"].items())
                           + ". Already a .3dm, nothing to convert.")
                else:
                    return self._err(f"Unsupported file type '{ext}'. Use .jcd, .igs, .stl, .obj or .3dm.")
        except Exception as e:  # report to the page instead of dropping the connection
            return self._err(f"Could not read file: {e}", 500)
        finally:
            self._prog(q)
        uid = uuid.uuid4().hex
        up = self.uploads[uid] = {"parts": parts, "name": name}
        self._send(200, json.dumps({"uid": uid, "log": log, "converted": converted, "candidates": self._cands(up)}))

    def _convert(self, q):
        up = self.uploads.get(q.get("uid", [""])[0])
        if up is None:
            return self._err("Upload expired, drop the file again.", 404)
        try:
            with tempfile.TemporaryDirectory() as td:
                dst = os.path.join(td, "out.3dm")
                todo = [p for p in up["parts"] if p["id"] not in self.results]
                for n, p in enumerate(todo):
                    self._prog(q, f"Writing the .3dm ({n + 1} of {len(todo)})", 10 + 60 * n / len(todo))
                    if p["kind"] == "curves":
                        writer.write_curves_3dm(dst, p["curves"])
                    elif p["kind"] == "iges":
                        if getattr(p["model"], "tree", None):
                            nurbscut.apply(p["model"], progress=lambda i, k, n=n: self._prog(
                                q, f"Building NURBS polysurfaces: piece {i + 1} of {k}", 10 + 60 * (n + 0.8 * i / k) / len(todo)))
                            self._prog(q, "Writing the .3dm", 10 + 60 * (n + 0.85) / len(todo))
                        iges.to_3dm(p["model"], dst)
                    else:
                        writer.write_3dm(dst, [(p["nm"], p["v"], p["f"])])
                    self.results[p["id"]] = _blob(dst)
                    nurbs_note = None
                    if p["kind"] == "iges" and getattr(p["model"], "nurbs", None):
                        nurbs_note = next((x for x in p["model"].notes[::-1] if x.startswith("NURBS result")), None)
                    self._prog(q, "Checking the .3dm", 10 + 60 * (n + 0.6) / len(todo))
                    model = p.get("model")
                    if model is not None and model.cut_mesh is not None and p["id"] in self.origs:
                        # The cut mesh in the file is the one already shown as the original; re-reading
                        # half a million triangles in Python would only add seconds. Check the file
                        # holds every object, then reuse that geometry for the Result view.
                        import rhino3dm
                        f3 = rhino3dm.File3dm.Read(dst)
                        want = (len(model.items) + len(model.cut_mesh) + len(model.extra)
                                + sum(1 for r in (model.nurbs or []) if r.get("ok") and r.get("brep") is not None))
                        if f3 is None or len(f3.Objects) != want:
                            raise IOError("the written .3dm does not contain every object")
                        groups = json.loads(unquote(self.origs[p["id"]][1])).get("groups", [])
                        info = json.dumps({"notes": [nurbs_note or "the NURBS solids are in the file on the hidden "
                                                     "Metal and Cutters layers"], "counts": {}, "groups": groups})
                        self.geoms[p["id"]] = (self.origs[p["id"]][0], quote(info))
                        continue
                    g = preview3dm.geometry_from_3dm(dst)
                    for gr in g["groups"]:
                        gr["color"] = _hex(gr["name"])
                    info = json.dumps({"notes": g["notes"], "counts": g["counts"], "groups": g["groups"]})
                    self.geoms[p["id"]] = (preview3dm.pack(g), quote(info))
        except Exception as e:
            return self._err(f"Conversion failed: {e}", 500)
        finally:
            self._prog(q)
        n = len(up["parts"])
        self._send(200, json.dumps({"log": f"Converted {n} part{'s' if n != 1 else ''} to .3dm.",
                                    "candidates": self._cands(up)}))


def serve(port: int = 8000, open_browser: bool = True) -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}"
    print(f"Serving on {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
