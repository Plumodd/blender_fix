"""Build a standalone, offline knee comparison from three knee_sample.py captures.

Run with py -3 -B -X utf8 tools/knee_viewer.py. Only the measured knee patches
are embedded, never the rest of the model, its materials, or the input files.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parents[1] / "work" / "mmd" / "knee"
PRESETS = (90, 115, 120, 130)


def packed(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode("ascii")


def normalized(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def normal_field(rest, frame, tri):
    """Average lighting normals across coincident seam splits, never positions."""
    corners = frame[tri].transpose(1, 0, 2)
    normal = normalized(np.cross(corners[1] - corners[0], corners[2] - corners[0]))
    key = np.rint(np.column_stack([rest, frame]) * 1e6).astype(np.int64)
    _, groups = np.unique(key, axis=0, return_inverse=True)
    groups = groups.ravel()
    sums = np.zeros_like(frame)
    for i, start in enumerate(corners):
        a, b = (corners[j % 3] - start for j in (i + 1, i + 2))
        rad = np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(axis=1))
        np.add.at(sums, groups[tri[:, i]], normal * rad[:, None])
    return normalized(sums[groups])


def edge_bits(tri, edges):
    """Bit k marks the real polygon edge opposite triangle vertex k."""
    bits = np.zeros(len(tri), dtype=np.uint8)
    if edges is not None:
        real = set(map(tuple, np.sort(edges, axis=1).tolist()))
        for k in range(3):
            pairs = np.sort(np.delete(tri, k, axis=1), axis=1)
            bits |= np.array([tuple(pair) in real for pair in pairs.tolist()], dtype=np.uint8) << k
    return bits


def capture(path):
    with np.load(path, allow_pickle=False) as data:
        angles = data["angles"].astype(float)
        joints = data["joints"].astype(float)
        origin = data["rest_joints"]
        # Blender may change a quad's tessellation when a pose moves. Reuse
        # equivalent index buffers but retain the exact layout of each frame.
        if "pose_tri" in data:
            frames_tri = data["pose_tri"].astype(np.intp)
            if frames_tri.ndim != 3 or frames_tri.shape[::2] != (len(angles), 3):
                raise ValueError(f"Invalid per-pose triangles in {path}")
            layouts, layout_ids = np.unique(frames_tri, axis=0, return_inverse=True)
            layout_ids = layout_ids.ravel()
        else:
            layouts = data["tri"].astype(np.intp)[None, :, :]
            layout_ids = np.zeros(len(angles), dtype=np.intp)
        rest_all = data["rest"]
        if not layouts.size or layouts.min() < 0 or layouts.max() >= len(rest_all):
            raise ValueError(f"Triangles outside the captured mesh in {path}")
        edges = data.get("edges")
        masks = [edge_bits(layout, edges) for layout in layouts]
        ids, inverse = np.unique(layouts, return_inverse=True)
        local = inverse.reshape(layouts.shape)
        rest = rest_all[ids].astype(float)
        frames = data["vertices"][:, ids, :].astype(float)
    if (len(ids) > 65535 or len(frames) != len(angles) or not np.isfinite(frames).all()
            or not (np.diff(angles) > 0).all() or len(angles) < 2):
        raise ValueError(f"Invalid or unsorted knee sample in {path}")
    length = np.linalg.norm(origin[2] - origin[1])
    if not np.isfinite(length) or length < 1e-5:
        raise ValueError(f"Invalid shin length in {path}")
    # Keep the same normalized orthographic frame as knee_panels.py. Coordinates
    # at each sample only undergo translation, rotation and a uniform scale.
    tilt = np.radians(25)
    positions, normals = [], []
    # A straight hip/knee/ankle chain does not determine its own side plane.
    # Use the best-conditioned pose as a camera reference at full extension.
    h, k, a = joints[np.argmin(abs(angles - 90.))]
    reference_axis = normalized(np.cross(a - k, h - k))
    for expected, (hip, knee, ankle), points, layout in zip(angles, joints, frames, layout_ids):
        thigh, calf = normalized(hip - knee), normalized(ankle - knee)
        cross = np.cross(calf, thigh)
        if np.linalg.norm(cross) < 1e-3:
            cross = reference_axis - thigh * (reference_axis @ thigh)
        axis = normalized(cross)
        angle = np.degrees(np.arccos(np.clip(-thigh @ calf, -1., 1.)))
        if not np.isfinite(angle) or abs(expected - angle) > .05 or axis[0] < 0.5:
            raise ValueError(f"Unexpected pose at {expected} degrees in {path}")
        back = normalized(np.cross(axis, -thigh))
        right = np.cos(tilt) * back + np.sin(tilt) * thigh
        down = np.sin(tilt) * back - np.cos(tilt) * thigh
        frame = np.stack([right, down, -axis])
        positions.append((points - knee) @ frame.T / length)
        normals.append(normal_field(rest, points, local[layout]) @ frame.T)
    return angles, {
        "count": len(ids), "positions": packed(positions, "<f4"),
        "normals": packed(np.rint(np.array(normals) * 32767), "<i2"),
        "layoutIDs": layout_ids.tolist(),
        "layouts": [{"triangles": packed(tri, "<u2"), "wire": packed(bits, "u1") if bits.any() else ""}
                    for tri, bits in zip(local, masks)],
    }


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>右膝屈曲对照 · Character Fit 0.2 / 0.3</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--fg:#eef4f6;--sub:#9fadb8;--line:#32414d;--mint:#79dec7;--bg:#10161c}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,"Microsoft YaHei",sans-serif}
main{height:100vh;height:100dvh;min-height:560px;max-width:1700px;margin:auto;display:flex;flex-direction:column;
     padding:clamp(18px,2.45vw,44px);gap:clamp(12px,2vh,23px)}
header,.controls,.instructions,.row,.tools,.toggles{display:flex;align-items:center}
header,.instructions{justify-content:space-between;gap:14px}
h1,h2,p{margin:0}
h1{font-size:clamp(25px,2.25vw,36px);letter-spacing:.03em;font-weight:660}
header p{color:var(--sub);font-size:14px;margin-top:4px}
button{cursor:pointer;color:var(--fg);font:inherit;transition:background .12s,border-color .12s;
       border:1px solid var(--line);background:#1b252f;border-radius:8px;line-height:1.1;
       padding:11px 15px;display:inline-flex;align-items:center;justify-content:center;gap:8px}
button:hover{background:#273541;border-color:#627886}
button[aria-pressed=true]{background:#213f3f;color:#9deedb;border-color:#508d81}
button:disabled{opacity:.38;cursor:default}
button[hidden],[hidden]{display:none!important}
button:focus-visible,input:focus-visible,canvas:focus-visible{outline:2px solid var(--mint);outline-offset:3px}
svg{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}
.tools,.toggles{gap:8px}
.panels{display:grid;flex:1;min-height:0;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.pane{position:relative;overflow:hidden;border-radius:13px;border:1px solid #31414e;container-type:inline-size;
      background:radial-gradient(ellipse at 50% 46%,#273944 0,#1c2933 75%,#1a2631 100%)}
canvas{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab}
canvas.drag{cursor:grabbing}
h2{position:absolute;left:18px;top:17px;pointer-events:none;display:flex;align-items:center;gap:9px;
   font-size:16px;letter-spacing:.02em;background:#111d25e8;padding:7px 11px;border-radius:6px}
h2 span{font-size:14px;letter-spacing:0;color:#c3cfd7;font-weight:500}
.new h2{color:var(--mint)}
.modes{position:absolute;top:16px;right:16px;display:flex;gap:3px;border-radius:9px;padding:3px;background:#0c171eee}
.modes button{font-size:14px;padding:8px 12px;color:#c3cfd7;border-color:transparent;background:transparent;border-radius:6px}
.modes button:hover{background:#2c424c}
.modes button[aria-pressed=true]{color:#0f302d;background:var(--mint);font-weight:650}
.instructions{color:var(--sub);font-size:13px;flex-wrap:wrap;gap:5px;margin-top:-5px}
.instructions span:last-child{font-variant-numeric:tabular-nums}
.controls{border-top:1px solid var(--line);gap:clamp(16px,2vw,34px);padding-top:clamp(14px,2vh,24px)}
.readout{min-width:140px;line-height:1.2}
.readout p{font-size:14px;color:var(--sub);margin-bottom:4px}
output{display:block;font-size:36px;color:var(--mint);font-weight:600;font-variant-numeric:tabular-nums}
.track{display:flex;align-items:center;gap:14px;flex:1;min-width:170px}
.track button{padding:9px}
.slider{flex:1;min-width:0}
input{display:block;margin:0;width:100%;height:32px;background:transparent;cursor:pointer;appearance:none;touch-action:none}
input::-webkit-slider-runnable-track{border-radius:2px;height:5px;background:linear-gradient(to right,var(--mint) var(--fill),#40515e var(--fill))}
input::-webkit-slider-thumb{appearance:none;border:3px solid #152129;background:var(--mint);width:21px;height:21px;margin-top:-8px;
                           box-shadow:0 0 0 1px #6dcab7;border-radius:50%}
input::-moz-range-track{height:5px;border-radius:2px;background:#40515e}
input::-moz-range-progress{height:5px;background:var(--mint)}
input::-moz-range-thumb{background:var(--mint);width:16px;height:16px;border-radius:50%;border:2px solid #152129}
.tick{color:var(--sub);font-size:13px;display:flex;justify-content:space-between;margin:0 3px}
.toggles button{font-weight:600;min-width:62px;font-size:16px;padding:13px 12px}
@media(max-width:950px){
 .controls{display:grid;grid-template-columns:125px 1fr;gap:12px}
 .toggles{grid-column:1/-1;justify-content:center}.toggles button{flex:1;max-width:145px}
 .readout{min-width:0}output{font-size:30px}header p{font-size:13px}
}
@media(max-width:670px) and (orientation:portrait){
 main{min-height:640px;padding:14px;gap:12px}
 header{gap:4px}h1{font-size:23px}header p{font-size:12px}
 header button{padding:10px;gap:6px;font-size:13px}.tools{gap:5px}.tools svg{display:none}
 .panels{grid-template-columns:1fr;grid-template-rows:repeat(2,minmax(0,1fr));gap:8px}
 h2{top:10px;left:10px;font-size:14px;padding:5px 9px;gap:6px}h2 span{font-size:12px}
 .instructions{font-size:12px;margin-top:-3px}
 .controls{grid-template-columns:95px 1fr;padding-top:10px;gap:10px}
 output{font-size:25px}.readout p{font-size:13px}.track{gap:9px}.track button{padding:7px}
 .toggles button{padding:11px 8px;font-size:15px;min-width:0}
}
@media(max-width:360px){
 #samples,.instructions span:last-child{display:none}
 .tools button{padding:9px 7px}
 .readout{font-size:22px}.track{gap:6px;min-width:0}
}
@media(max-height:530px) and (orientation:landscape){
 main{padding:12px;gap:8px;min-height:370px}
 h1{font-size:22px}header p,.instructions{display:none}h2{font-size:14px;left:8px;top:8px;padding:5px 8px}
 .controls{padding-top:8px;display:flex;gap:14px}.readout{min-width:102px}output{font-size:24px}
 .toggles button{min-width:40px;padding:9px 7px;font-size:14px}.track{gap:6px}
}
@container (max-width:440px){
 h2{top:10px;left:10px;font-size:14px;padding:7px 9px;gap:5px}h2 span{font-size:13px}
 h2 .app{display:none}
 .modes{top:10px;right:10px;padding:2px;gap:1px}
 .modes button{font-size:13px;padding:8px}
}
@container (max-width:270px){
 .modes{top:auto;bottom:8px;right:8px}
}
</style>
</head>
<body>
<main>
<header>
  <div><h1>右膝屈曲对照</h1><p>桑多涅　/　袜层 · 正交视图</p></div>
  <div class="tools">
    <button id="wire" aria-pressed="false" hidden><svg viewBox="0 0 24 24"><path d="M3 5l15-3 3 16-15 3zM10 4l3 16M5 13l14-3"/></svg>布线</button>
    <button id="reset" title="恢复正交侧视和初始缩放"><svg viewBox="0 0 24 24"><path d="M4 10a8 8 0 1 1 2 8M4 4v6h6"/></svg>重置视角</button>
  </div>
</header>
<div class="panels">
  <section class="pane"><canvas tabindex="0" aria-label="原版右膝，拖动旋转视角"></canvas><h2>原版 <span><span class="app">Character Fit </span>0.2</span></h2></section>
  <section class="pane new">
    <canvas tabindex="0" aria-label="新版右膝，拖动旋转视角"></canvas>
    <h2>新版 <span><span class="app">Character Fit </span>0.3</span></h2>
    <div class="modes" role="group" aria-label="新版网格">
      <button id="loops" aria-pressed="true">连续环线</button>
      <button id="keep" aria-pressed="false">保留原顶点</button>
    </div>
  </section>
</div>
<div class="instructions">
  <span>拖动同步旋转　·　滚轮缩放　·　双击复位</span>
  <span id="view"></span>
</div>
<section class="controls">
  <div class="readout"><p>实际屈膝角</p><output for="angle" id="degrees" aria-live="polite">120°</output></div>
  <div class="track">
    <button id="back" aria-label="上一采样角度"><svg viewBox="0 0 24 24"><path d="M15 5l-7 7 7 7"/></svg></button>
    <div class="slider">
      <input type="range" id="angle" aria-label="实际屈膝角度，按实测采样点切换" step="any">
      <div class="tick"><span id="minA"></span><span id="samples"></span><span id="maxA"></span></div>
    </div>
    <button id="next" aria-label="下一采样角度"><svg viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></svg></button>
  </div>
  <div class="toggles" id="presets"></div>
</section>
</main>
<script>
"use strict";
const data = __FRAMES__, angles=data.angles, last=angles.length-1;
const $=id=>document.getElementById(id), clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const unpack=(text,T)=>new T(Uint8Array.from(atob(text),c=>c.charCodeAt(0)).buffer);
const models=data.models.map(m=>({
  size:m.count*3,pos:unpack(m.positions,Float32Array),norm:unpack(m.normals,Int16Array),
  xy:new Float64Array(m.count*3),normal:new Float64Array(m.count*3),
  layoutIDs:m.layoutIDs,layouts:m.layouts.map(layout=>({
    tri:unpack(layout.triangles,Uint16Array),edges:unpack(layout.wire,Uint8Array)
  }))
}));
const panels=Array.from(document.querySelectorAll("canvas"),(canvas,i)=>({
  canvas,ctx:canvas.getContext("2d"),model:models[i]
}));
let yaw=0,pitch=0,zoom=1,wire=false,index=0,pending=false,drag=null;
const rad=Math.PI/180;
const label=x=>Number(x.toFixed(2))+"°";
function draw(p) {
  const c=p.canvas, rect=c.getBoundingClientRect();
  const ss=clamp(1100/Math.max(rect.width,rect.height),1.1,2);
  const cw=Math.max(1,Math.round(rect.width*ss)),ch=Math.max(1,Math.round(rect.height*ss));
  const baseScale=Math.min(cw/.74,ch/.64),scale=baseScale*zoom;
  // A guard band lets the same lighting samples extend beyond the viewport.
  const pad=Math.ceil(baseScale*.023*2.6)+2,W=cw+2*pad,H=ch+2*pad;
  if(!p.buffer || c.width!==cw || c.height!==ch) {
    c.width=cw;c.height=ch;p.buffer=p.ctx.createImageData(W,H);
    p.depth=new Float32Array(W*H);p.light=new Float32Array(W*H);
    p.direction=new Int16Array(W*H*3);
  }
  const zbuf=p.depth, shade=p.light, rgba=p.buffer.data,direction=p.direction;
  zbuf.fill(-Infinity);rgba.fill(0);
  const cy=Math.cos(yaw*rad),sy=Math.sin(yaw*rad),cp=Math.cos(pitch*rad),sp=Math.sin(pitch*rad);
  const tx=W*.5-.16*baseScale*Math.sin((angles[index]-25)*rad)*cy;
  const ty=H*.5+baseScale*(.008+.054*clamp((angles[index]-90)/30,0,1));
  const m=p.model,xyz=m.xy,norm=m.normal,src=m.pos,ns=m.norm,base=index*m.size;
  for(let k=0;k<m.size;k+=3) {
    const i=base+k,x=src[i],y=src[i+1],z=src[i+2],z1=cy*z-sy*x;
    xyz[k]=tx+scale*(cy*x+sy*z);
    xyz[k+1]=ty+scale*(cp*y-sp*z1);xyz[k+2]=scale*(sp*y+cp*z1);
    const a=ns[i],b=ns[i+1],d=ns[i+2],d1=cy*d-sy*a;
    norm[k]=cy*a+sy*d;norm[k+1]=cp*b-sp*d1;norm[k+2]=sp*b+cp*d1;
  }
  // Orthographic per-pixel z-buffer. The face indices define coverage only.
  // A line is shaded exclusively if the original Blender edge list contains it.
  const {tri,edges}=m.layouts[m.layoutIDs[index]];
  for(let k=0;k<tri.length;k+=3) {
    const a=3*tri[k],b=3*tri[k+1],d=3*tri[k+2];
    const x0=xyz[a],y0=xyz[a+1],z0=xyz[a+2],x1=xyz[b],y1=xyz[b+1],x2=xyz[d],y2=xyz[d+1];
    const ux=x1-x0,uy=y1-y0,vx=x2-x0,vy=y2-y0,det=ux*vy-uy*vx;
    if(Math.abs(det)<1.e-7)continue;
    const left=Math.max(0,Math.ceil(Math.min(x0,x1,x2))),right=Math.min(W-1,Math.floor(Math.max(x0,x1,x2)));
    const top=Math.max(0,Math.ceil(Math.min(y0,y1,y2))),bottom=Math.min(H-1,Math.floor(Math.max(y0,y1,y2)));
    if(left>right || top>bottom)continue;
    const uxStep=vy/det, vxStep=-uy/det, flags=wire?edges[k/3]:0;
    const ha=flags&1?Math.abs(det)/Math.hypot(x1-x2,y1-y2):0;
    const hb=flags&2?Math.abs(det)/Math.hypot(vx,vy):0;
    const hc=flags&4?Math.abs(det)/Math.hypot(ux,uy):0;
    for(let y=top;y<=bottom;y++){
      let u=((left-x0)*vy-(y-y0)*vx)/det, v=((y-y0)*ux-(left-x0)*uy)/det;
      for(let x=left,t=y*W+left;x<=right;x++,t++,u+=uxStep,v+=vxStep){
        const w=1-u-v;if(w< -1.e-7||u< -1.e-7||v< -1.e-7)continue;
        const z=w*z0+u*xyz[b+2]+v*xyz[d+2];
        if(z<=zbuf[t])continue;
        zbuf[t]=z;
        const nx=w*norm[a]+u*norm[b]+v*norm[d],ny=w*norm[a+1]+u*norm[b+1]+v*norm[d+1];
        const nz=w*norm[a+2]+u*norm[b+2]+v*norm[d+2];
        const inv=(nz<0?-1:1)/Math.sqrt(nx*nx+ny*ny+nz*nz+1.e-6);
        const facing=nz*inv, diffuse=Math.max(0,(-.42*nx-.68*ny+.60*nz)*inv);
        direction[3*t]=32767*nx*inv;direction[3*t+1]=32767*ny*inv;direction[3*t+2]=32767*facing;
        const half=Math.max(0,(-.24*nx-.38*ny+.89*nz)*inv);
        const h2=half*half,h4=h2*h2,h8=h4*h4;
        let light=.39+.51*diffuse-.055*ny*inv+.075*facing+.17*(1-facing)*(1-facing)+.08*h8*h8;
        if(flags) {
          const dist=Math.min(ha?w*ha:1e4,hb?u*hb:1e4,hc?v*hc:1e4);
          light*=1-.85*clamp(1.1-dist/(ss*.99),0,1);
        }
        shade[t]=light;
      }
    }
  }
  // Screen-space occlusion is a lighting term only. It never changes coverage.
  const offsets=[],dx=[],dy=[],radius=Math.max(2,Math.round(scale*.023));
  for(let j=0;j<8;j++){
    const r=radius*(.35+.09*j);
    dx.push(Math.round(r*Math.cos(j*2.4)));dy.push(Math.round(r*Math.sin(j*2.4)));
    offsets.push(dx[j]+W*dy[j]);
  }
  for(let y=pad;y<H-pad;y++){
    for(let x=pad,t=y*W+pad;x<W-pad;x++,t++){
      const z=zbuf[t];if(z===-Infinity)continue;
      const nx=direction[3*t],ny=direction[3*t+1],nz=direction[3*t+2];
      let occ=0;
      for(let j=0;j<8;j++){
        const dz=zbuf[t+offsets[j]]-z;
        const positive=dx[j]*nx+dy[j]*ny+dz*nz;
        if(!(positive>0))continue;
        const d2=dx[j]*dx[j]+dy[j]*dy[j]+dz*dz;
        if(d2<4*radius*radius)occ+=Math.max(0,positive/(32767*Math.sqrt(d2))-.07)*(1-d2/(4*radius*radius));
      }
      const lum=shade[t]*Math.max(.48,1-.136*occ),i=t*4;
      rgba[i]=235*lum+4;rgba[i+1]=216*lum+7;rgba[i+2]=194*lum+11;rgba[i+3]=255;
    }
  }
  p.ctx.putImageData(p.buffer,-pad,-pad);
}
function repaint(){
  if(pending)return;
  pending=true;
  requestAnimationFrame(()=>{
    pending=false;panels.forEach(draw);
    const name=(yaw===0&&pitch===0)?"正交侧视":"水平 "+Math.round(yaw)+"°　俯仰 "+Math.round(pitch)+"°";
    $("view").textContent=name+"　·　"+Math.round(zoom*100)+"%";
  });
}
const slider=$("angle");
slider.min=angles[0];slider.max=angles[last];
$("minA").textContent=label(angles[0]);$("maxA").textContent=label(angles[last]);
$("samples").textContent=angles.length+" 个实测角度";
function nearest(value) {
  let best=0;
  for(let i=1;i<=last;i++)if(Math.abs(angles[i]-value)<Math.abs(angles[best]-value))best=i;
  return best;
}
function select(i) {
  index=clamp(i,0,last);const angle=angles[index];
  slider.value=angle;slider.setAttribute("aria-valuetext",label(angle));
  slider.style.setProperty("--fill",100*(angle-angles[0])/(angles[last]-angles[0])+"%");
  $("degrees").value=label(angle);
  $("back").disabled=index===0;$("next").disabled=index===last;
  for(const b of $("presets").children)b.setAttribute("aria-pressed",Number(b.dataset.angle)===angle);
  repaint();
}
for(const angle of data.presets){
  const b=document.createElement("button");b.textContent=label(angle);b.dataset.angle=angle;
  b.onclick=()=>select(nearest(angle));$("presets").append(b);
}
slider.oninput=()=>select(nearest(Number(slider.value)));
$("back").onclick=()=>select(index-1);$("next").onclick=()=>select(index+1);
document.addEventListener("keydown",event=>{
  if(event.altKey||event.ctrlKey||event.metaKey)return;
  const choices={ArrowLeft:index-1,ArrowRight:index+1,ArrowDown:index-1,ArrowUp:index+1,Home:0,End:last};
  if(Object.hasOwn(choices,event.key)){event.preventDefault();select(choices[event.key]);}
  if(event.key==="Escape")reset();
});
function reset(){yaw=0;pitch=0;zoom=1;repaint()}
$("reset").onclick=reset;
function mode(keep) {
  panels[1].model=models[keep?2:1];
  $("loops").setAttribute("aria-pressed",!keep);
  $("keep").setAttribute("aria-pressed",keep);
  panels[1].canvas.setAttribute("aria-label","新版右膝，"+(keep?"保留原顶点":"连续环线")+"，拖动旋转视角");
  $("wire").hidden=!panels.every(p=>p.model.layouts.every(layout=>layout.edges.length>0));
  if($("wire").hidden){wire=false;$("wire").setAttribute("aria-pressed",false)}
  repaint();
}
$("loops").onclick=()=>mode(false);
$("keep").onclick=()=>mode(true);
$("wire").onclick=()=>{wire=!wire;$("wire").setAttribute("aria-pressed",wire);repaint()};
for(const {canvas} of panels){
  canvas.onpointerdown=e=>{
    if(e.button!==0||drag)return;
    canvas.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,yaw,pitch};
    canvas.classList.add("drag");
  };
  canvas.onpointermove=e=>{
    if(!drag||drag.id!==e.pointerId)return;
    yaw=clamp(drag.yaw+(e.clientX-drag.x)*.42,-82,82);
    pitch=clamp(drag.pitch-(e.clientY-drag.y)*.36,-55,55);
    repaint();
  };
  canvas.onlostpointercapture=()=>{drag=null;canvas.classList.remove("drag")};
  canvas.ondblclick=reset;
  canvas.addEventListener("wheel",e=>{
    if(e.ctrlKey)return;
    e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.001),.7,2.6);repaint();
  },{passive:false});
  new ResizeObserver(repaint).observe(canvas);
}
mode(false);
select(nearest(120));
</script>
</body>
</html>
"""


def build(folder, output):
    first, models = None, []
    for tag in ("before", "candidate", "keep"):
        angles, model = capture(folder / f"{tag}.npz")
        if first is None:
            first = angles
        if not np.array_equal(first, angles) or not all(deg in angles for deg in PRESETS):
            raise ValueError("Need aligned captures, including 90, 115, 120, and 130 degrees")
        models.append(model)
        print(f"{tag}: {model['count']} vertices, {len(model['layouts'])} tessellations")
    payload = {"angles": first.tolist(), "presets": PRESETS, "models": models}
    html = HTML.replace("__FRAMES__", json.dumps(payload, separators=(",", ":"), allow_nan=False))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"{output} ({output.stat().st_size:,} bytes), {len(first)} poses")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE)
    cli.add_argument("--output", type=Path, default=HERE / "viewer.html")
    args = cli.parse_args()
    build(args.folder, args.output)
